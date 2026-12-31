use aixr_collective::{Error, PeerGroup, PeerLimits, ReceiptStatus};
use aixr_core::{DType, Tensor};
use std::{
    sync::{Arc, Barrier},
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(2);
#[test]
fn actual_four_rank_rings_preserve_storage_sequence_and_exact_payload() {
    let (group, ranks) = PeerGroup::new(4, PeerLimits::default()).unwrap();
    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        let workers = ranks
            .into_iter()
            .map(|mut rank| {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    let id = rank.id();
                    let source = (id + 3) % 4;
                    let dst = (id + 1) % 4;
                    for seq in 0..80 {
                        let raw = Tensor::from_f64(
                            vec![id as f64, seq as f64, 9e15 + id as f64, -0.],
                            &[2, 2],
                        )
                        .unwrap();
                        let t = raw.transpose(0, 1).unwrap();
                        let receipt = rank.try_send(dst, t).unwrap();
                        assert_eq!(receipt.sequence(), seq);
                        let got = rank.receive(source, &[2, 2], DType::F64, WAIT).unwrap();
                        assert_eq!(got.sequence, seq);
                        assert_eq!(
                            got.tensor
                                .to_vec_f64()
                                .unwrap()
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            [source as f64, 9e15 + source as f64, seq as f64, -0.]
                                .map(f64::to_bits)
                        );
                        receipt.wait(WAIT).unwrap();
                        assert_eq!(receipt.poll().unwrap(), ReceiptStatus::Delivered);
                    }
                    barrier.wait();
                })
            })
            .collect::<Vec<_>>();
        for w in workers {
            w.join().unwrap();
        }
    });
    let stats = group.stats().unwrap();
    assert_eq!(stats.pending_messages, 0);
    assert_eq!(stats.pending_backing_bytes, 0);
    assert_eq!(stats.delivered_messages, 320);
    println!(
        "320 actual FIFO rank tensor transfers; peak {} messages, {} backing bytes",
        stats.peak_pending_messages, stats.peak_pending_backing_bytes
    );
}
#[test]
fn bounded_mailbox_nonblocking_send_rejection_preserves_payload_and_sequence() {
    let (group, mut ranks) = PeerGroup::new(
        2,
        PeerLimits {
            max_pending_messages: 1,
            max_pending_backing_bytes: 64,
            ..Default::default()
        },
    )
    .unwrap();
    let mut a = ranks.remove(0);
    let mut b = ranks.remove(0);
    let original = Tensor::from_f32(vec![1., 2., 3., 4.], &[4]).unwrap();
    let first = a.try_send(1, original.clone()).unwrap();
    assert_eq!(first.poll().unwrap(), ReceiptStatus::Pending);
    let (error, rejected) = *a.try_send(1, original.clone()).unwrap_err();
    assert!(matches!(error, Error::Limit(_)));
    assert!(rejected.shares_storage(&original));
    let got = b.receive(0, &[4], DType::F32, WAIT).unwrap();
    assert!(got.tensor.shares_storage(&original));
    assert_eq!(got.sequence, 0);
    first.wait(WAIT).unwrap();
    let next = a.try_send(1, rejected).unwrap();
    assert_eq!(next.sequence(), 1);
    assert_eq!(
        b.receive(0, &[4], DType::F32, WAIT)
            .unwrap()
            .tensor
            .to_vec_f64()
            .unwrap(),
        vec![1., 2., 3., 4.]
    );
    next.wait(WAIT).unwrap();
    assert_eq!(group.stats().unwrap().pending_backing_bytes, 0);
}
#[test]
fn mismatch_timeout_cancel_drop_abort_pending_receipts() {
    for kind in 0..4 {
        let (group, mut ranks) = PeerGroup::new(2, PeerLimits::default()).unwrap();
        let mut a = ranks.remove(0);
        let mut b = ranks.remove(0);
        let receipt = a
            .try_send(1, Tensor::from_f64(vec![7.], &[1]).unwrap())
            .unwrap();
        match kind {
            0 => assert_eq!(
                b.receive(0, &[2], DType::F64, WAIT).unwrap_err(),
                Error::Mismatch
            ),
            1 => assert_eq!(
                receipt.wait(Duration::from_millis(1)).unwrap_err(),
                Error::Timeout
            ),
            2 => group.cancel().unwrap(),
            _ => {
                drop(b);
            }
        }
        assert!(receipt.poll().is_err());
        assert_eq!(group.stats().unwrap().pending_messages, 0);
    }
}

#[test]
fn retention_charges_real_backing_not_only_tiny_view_and_direction_cap() {
    let (_, mut ranks) = PeerGroup::new(
        3,
        PeerLimits {
            max_pending_backing_bytes: 8,
            max_directions: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut a = ranks.remove(0);
    let mut b = ranks.remove(0);
    let from_large = Tensor::from_f64(vec![1., 2., 3., 4.], &[4])
        .unwrap()
        .slice(0, 0, 1, 1)
        .unwrap();
    assert!(matches!(
        a.try_send(1, from_large).unwrap_err().0,
        Error::Limit(_)
    ));
    let tiny = Tensor::from_f64(vec![1.], &[1]).unwrap();
    let receipt = a.try_send(1, tiny.clone()).unwrap();
    b.receive(0, &[1], DType::F64, WAIT).unwrap();
    receipt.wait(WAIT).unwrap();
    assert!(matches!(
        a.try_send(2, tiny).unwrap_err().0,
        Error::Limit(_)
    ));
}

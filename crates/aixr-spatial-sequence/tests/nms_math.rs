use aixr_spatial_sequence::{non_max_suppression, BoxEncoding, NmsConfig};
#[test]
fn batched_nms_dynamic_indices_and_bounds() {
    let corners = [
        0., 0., 2., 2., 0.1, 0.1, 2.1, 2.1, 4., 4., 6., 6., 6., 6., 4., 4.,
    ];
    let scores = [0.9, 0.9, 0.8, 0.7, 0.3, 0.8, 0.5, 0.9];
    let cfg = NmsConfig {
        encoding: BoxEncoding::CornersYxyx,
        max_per_class: 3,
        score_threshold: 0.2,
        iou_threshold: 0.5,
        max_output_rows: 12,
        max_comparisons: 100,
    };
    let mut boxes = corners.to_vec();
    boxes.extend(corners);
    let mut s = scores.to_vec();
    s.extend(scores);
    assert_eq!(
        non_max_suppression(&boxes, &s, 2, 2, 4, cfg).unwrap(),
        vec![
            [0, 0, 0],
            [0, 0, 2],
            [0, 1, 3],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 2],
            [1, 1, 3],
            [1, 1, 1]
        ]
    );
    let center = [
        1., 1., 2., 2., 1.1, 1.1, 2., 2., 5., 5., 2., 2., 5., 5., 2., 2.,
    ];
    assert_eq!(
        non_max_suppression(
            &center,
            &scores,
            1,
            2,
            4,
            NmsConfig {
                encoding: BoxEncoding::CenterXywh,
                ..cfg
            }
        )
        .unwrap(),
        vec![[0, 0, 0], [0, 0, 2], [0, 1, 3], [0, 1, 1]]
    );
    assert!(non_max_suppression(
        &boxes,
        &s,
        2,
        2,
        4,
        NmsConfig {
            max_comparisons: 0,
            ..cfg
        }
    )
    .is_err());
    assert!(non_max_suppression(
        &boxes,
        &s,
        2,
        2,
        4,
        NmsConfig {
            max_output_rows: 1,
            ..cfg
        }
    )
    .is_err());
    assert!(non_max_suppression(
        &boxes,
        &s,
        2,
        2,
        4,
        NmsConfig {
            max_per_class: 0,
            ..cfg
        }
    )
    .unwrap()
    .is_empty());
}

use aixr_core::{functionalize::*, Tensor};
#[test]
fn transposed_sliced_aliases_observe_new_base_without_rewriting_old_snapshots() {
    let mut checks = 0;
    for rows in 2..8 {
        for cols in 2..9 {
            let original = (0..rows * cols).map(|i| i as f64).collect::<Vec<_>>();
            let x = Tensor::from_f64(original.clone(), &[rows, cols]).unwrap();
            let y = Tensor::from_f64(vec![3.], &[]).unwrap();
            let cmds = [
                Instruction::Alias {
                    source: 0,
                    view: View::Permute(vec![1, 0]),
                },
                Instruction::Alias {
                    source: 2,
                    view: View::Slice {
                        axis: 0,
                        start: 1,
                        end: cols,
                        step: 2,
                    },
                },
                Instruction::Snapshot { source: 3 },
                Instruction::Update {
                    target: 3,
                    source: 1,
                    op: Binary::Add,
                },
                Instruction::Update {
                    target: 3,
                    source: 3,
                    op: Binary::Mul,
                },
                Instruction::Compute {
                    left: 0,
                    right: 1,
                    op: Binary::Sub,
                },
            ];
            let e = execute(&[x.clone(), y], &cmds, &[0, 2, 3, 4, 5], Limits::default()).unwrap();
            let expected = original
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if i % cols % 2 == 1 {
                        (v + 3.).powi(2)
                    } else {
                        *v
                    }
                })
                .collect::<Vec<_>>();
            let mut transpose = Vec::new();
            let mut slice = Vec::new();
            let mut before = Vec::new();
            for j in 0..cols {
                for i in 0..rows {
                    transpose.push(expected[i * cols + j]);
                    if j % 2 == 1 {
                        slice.push(expected[i * cols + j]);
                        before.push(original[i * cols + j]);
                    }
                }
            }
            let difference = expected.iter().map(|v| v - 3.).collect::<Vec<_>>();
            for (t, v) in e
                .outputs
                .iter()
                .zip([expected, transpose, slice, before, difference])
            {
                assert_eq!(t.to_vec_f64().unwrap(), v);
                checks += v.len();
            }
            assert_eq!(
                e.writes
                    .iter()
                    .map(|w| (w.previous_version, w.produced_version))
                    .collect::<Vec<_>>(),
                [(0, 1), (1, 2)]
            );
            assert_eq!(x.to_vec_f64().unwrap(), original);
            assert_eq!(e.copied_backing_bytes, rows * cols * 8 * 2);
        }
    }
    println!("{checks} exact scalar outputs");
}
#[test]
fn overlapping_source_reads_old_value_and_failed_program_does_not_mutate_input() {
    let x = Tensor::from_f32((0..9).map(|n| n as f32).collect(), &[9]).unwrap();
    let commands = [
        Instruction::Alias {
            source: 0,
            view: View::Slice {
                axis: 0,
                start: 0,
                end: 8,
                step: 1,
            },
        },
        Instruction::Alias {
            source: 0,
            view: View::Slice {
                axis: 0,
                start: 1,
                end: 9,
                step: 1,
            },
        },
        Instruction::CopyInto {
            target: 2,
            source: 1,
        },
    ];
    let applied = execute(std::slice::from_ref(&x), &commands, &[0], Limits::default()).unwrap();
    assert_eq!(
        applied.outputs[0].to_vec_f32().unwrap(),
        [0., 0., 1., 2., 3., 4., 5., 6., 7.]
    );
    let scalar = Tensor::from_f32(vec![3.], &[]).unwrap();
    let mut cmds = commands.to_vec();
    cmds.push(Instruction::Alias {
        source: 0,
        view: View::Slice {
            axis: 0,
            start: 0,
            end: 1,
            step: 1,
        },
    });
    cmds.push(Instruction::Alias {
        source: 3,
        view: View::Broadcast(vec![9]),
    });
    cmds.push(Instruction::CopyInto {
        target: 4,
        source: 0,
    });
    assert!(execute(std::slice::from_ref(&x), &cmds, &[0], Limits::default()).is_err());
    assert_eq!(
        x.to_vec_f32().unwrap(),
        (0..9).map(|n| n as f32).collect::<Vec<_>>()
    );
    assert!(execute(
        &[scalar],
        &[Instruction::Alias {
            source: 0,
            view: View::Broadcast(vec![100])
        }],
        &[],
        Limits {
            max_elements: 5,
            ..Limits::default()
        }
    )
    .is_err());
}

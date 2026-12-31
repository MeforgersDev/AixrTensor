use aixr_core::{DType, DeviceId, Error, Layout, Tensor, MAX_RANK};

fn values(shape: &[usize]) -> Vec<f64> {
    let n: usize = shape.iter().product();
    (0..n).map(|v| v as f64 + 0.25).collect()
}

// Independent row-major reference indexing, not the candidate stride code.
fn row_major_index(shape: &[usize], index: &[usize]) -> usize {
    shape
        .iter()
        .zip(index)
        .fold(0, |offset, (&dim, &item)| offset * dim + item)
}

fn all_indices(shape: &[usize]) -> Vec<Vec<usize>> {
    fn visit(shape: &[usize], prefix: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if prefix.len() == shape.len() {
            out.push(prefix.clone());
            return;
        }
        for i in 0..shape[prefix.len()] {
            prefix.push(i);
            visit(shape, prefix, out);
            prefix.pop();
        }
    }
    let mut out = Vec::new();
    visit(shape, &mut Vec::new(), &mut out);
    out
}

fn all_shapes(rank: usize, dims: &[usize]) -> Vec<Vec<usize>> {
    if rank == 0 {
        return vec![vec![]];
    }
    let smaller = all_shapes(rank - 1, dims);
    let mut out = Vec::new();
    for shape in smaller {
        for &dim in dims {
            let mut x = shape.clone();
            x.push(dim);
            out.push(x);
        }
    }
    out
}

fn all_permutations(rank: usize) -> Vec<Vec<usize>> {
    fn visit(remaining: &mut Vec<usize>, prefix: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if remaining.is_empty() {
            out.push(prefix.clone());
            return;
        }
        for i in 0..remaining.len() {
            let axis = remaining.remove(i);
            prefix.push(axis);
            visit(remaining, prefix, out);
            prefix.pop();
            remaining.insert(i, axis);
        }
    }
    let mut out = Vec::new();
    visit(&mut (0..rank).collect(), &mut Vec::new(), &mut out);
    out
}

#[test]
fn scalar_has_one_element_and_no_axes() {
    let t = Tensor::from_f64(vec![1.25], &[]).unwrap();
    assert_eq!(t.rank(), 0);
    assert_eq!(t.numel(), 1);
    assert_eq!(t.shape(), &[]);
    assert_eq!(t.strides(), &[]);
    assert_eq!(t.get_f64(&[]), Ok(1.25));
    assert_eq!(t.get_linear_f64(0), Ok(1.25));
    assert_eq!(t.to_vec_f64().unwrap(), vec![1.25]);
    assert_eq!(t.device(), DeviceId::Cpu);
    assert_eq!(t.layout().max_offset(), Some(0));
    assert!(t.is_contiguous());
    assert!(t.permute(&[]).unwrap().shares_storage(&t));
    assert!(matches!(t.transpose(0, 0), Err(Error::Bounds(_))));
    assert!(matches!(t.get_linear_f64(1), Err(Error::Bounds(_))));
    assert!(matches!(t.get_f64(&[0]), Err(Error::Shape(_))));
}

#[test]
fn typed_storage_and_exact_constructor_validation() {
    let a = Tensor::from_f32(vec![1.0, 2.0], &[2]).unwrap();
    let b = Tensor::from_f64(vec![1.0, 2.0], &[2]).unwrap();
    assert_eq!(a.dtype(), DType::F32);
    assert_eq!(b.dtype(), DType::F64);
    assert_eq!(a.logical_bytes(), Ok(8));
    assert_eq!(b.logical_bytes(), Ok(16));
    assert_eq!(a.storage_bytes(), 8);
    assert_eq!(b.storage_bytes(), 16);
    assert_eq!(a.as_f32_slice().unwrap().unwrap(), &[1.0, 2.0]);
    assert_eq!(b.as_f64_slice().unwrap().unwrap(), &[1.0, 2.0]);
    assert!(matches!(a.as_f64_slice(), Err(Error::DType(_))));
    assert!(matches!(b.as_f32_slice(), Err(Error::DType(_))));
    assert!(matches!(
        Tensor::from_f32(vec![1.0], &[2]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        Tensor::from_f64(vec![], &[]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        Tensor::from_f64(vec![1.0], &[0]),
        Err(Error::Shape(_))
    ));
    assert_eq!(DType::F32.promote(DType::F64), DType::F64);
    assert_eq!(DType::F64.promote(DType::F32), DType::F64);
    assert_eq!(DType::F32.promote(DType::F32), DType::F32);
}

#[test]
fn empty_huge_shapes_do_not_overflow_unused_products() {
    let shape = [0, usize::MAX, usize::MAX];
    let t = Tensor::from_f32(vec![], &shape).unwrap();
    assert_eq!(t.shape(), &shape);
    assert_eq!(t.numel(), 0);
    assert!(t.is_empty());
    assert!(t.is_contiguous());
    assert_eq!(t.logical_bytes(), Ok(0));
    assert_eq!(t.storage_bytes(), 0);
    assert_eq!(t.layout().max_offset(), None);
    assert_eq!(t.as_f32_slice().unwrap().unwrap(), &[]);
    assert_eq!(t.to_vec_f64().unwrap(), Vec::<f64>::new());
    assert!(t.reshape(&[usize::MAX, 0, usize::MAX]).is_ok());
    assert!(t.permute(&[2, 0, 1]).is_ok());
    assert!(t.slice(1, usize::MAX, usize::MAX, 1).is_ok());
    assert!(matches!(t.get_linear_f64(0), Err(Error::Bounds(_))));
}

#[test]
fn shape_and_layout_fail_without_allocation() {
    assert!(matches!(
        Layout::checked_numel(&[usize::MAX, 2]),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Tensor::zeros(&[usize::MAX], DType::F64),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Tensor::ones(&[isize::MAX as usize], DType::F32),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Layout::contiguous(&vec![1; MAX_RANK + 1]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(Layout::new(&[2], &[], 0, 2), Err(Error::Shape(_))));
    assert!(matches!(
        Layout::new(&[2], &[1], 1, 2),
        Err(Error::Bounds(_))
    ));
    assert!(matches!(Layout::new(&[], &[], 2, 2), Err(Error::Bounds(_))));
    assert!(matches!(
        Layout::new(&[2], &[usize::MAX], 1, usize::MAX),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Layout::new(&[0], &[0], 3, 2),
        Err(Error::Bounds(_))
    ));
    assert!(Layout::new(&[0], &[0], 2, 2).is_ok());
    assert!(Layout::contiguous(&vec![1; MAX_RANK]).is_ok());
}

#[test]
fn constructors_fill_dtype_and_shape() {
    let a = Tensor::zeros(&[2, 3], DType::F32).unwrap();
    let b = Tensor::ones(&[2, 3], DType::F64).unwrap();
    let c = Tensor::full(&[2, 3], DType::F32, 2.25).unwrap();
    assert_eq!(a.to_vec_f32().unwrap(), vec![0.0; 6]);
    assert_eq!(b.to_vec_f64().unwrap(), vec![1.0; 6]);
    assert_eq!(c.to_vec_f64().unwrap(), vec![2.25; 6]);
    assert_eq!(a.strides(), &[3, 1]);
    assert_eq!(
        Tensor::zeros(&[], DType::F64).unwrap().get_f64(&[]),
        Ok(0.0)
    );
    assert!(Tensor::ones(&[0], DType::F32).unwrap().is_empty());
}

#[test]
fn contiguous_offsets_exhaustive_small_shapes() {
    for rank in 0..=4 {
        for shape in all_shapes(rank, &[0, 1, 2, 3]) {
            let layout = Layout::contiguous(&shape).unwrap();
            let coordinates = all_indices(&shape);
            let expected: Vec<_> = coordinates
                .iter()
                .map(|idx| row_major_index(&shape, idx))
                .collect();
            assert_eq!(layout.numel(), coordinates.len(), "{shape:?}");
            assert_eq!(
                layout.logical_offsets().collect::<Vec<_>>(),
                expected,
                "{shape:?}"
            );
            for idx in coordinates {
                assert_eq!(layout.index_offset(&idx), Ok(row_major_index(&shape, &idx)));
            }
            for (flat, &offset) in expected.iter().enumerate() {
                assert_eq!(layout.linear_offset(flat), Ok(offset));
            }
            assert!(layout.is_contiguous());
            assert!(matches!(
                layout.linear_offset(expected.len()),
                Err(Error::Bounds(_))
            ));
        }
    }
}

#[test]
fn arbitrary_validated_stride_offsets_and_double_ended_iteration() {
    // Offset 2 plus noncanonical strides. Index mapping is 2 + i*5 + j*2.
    let l = Layout::new(&[2, 3], &[5, 2], 2, 12).unwrap();
    assert_eq!(l.max_offset(), Some(11));
    assert!(!l.is_contiguous());
    assert_eq!(
        l.logical_offsets().collect::<Vec<_>>(),
        vec![2, 4, 6, 7, 9, 11]
    );
    let mut it = l.logical_offsets();
    assert_eq!(it.len(), 6);
    assert_eq!(it.next(), Some(2));
    assert_eq!(it.next_back(), Some(11));
    assert_eq!(it.nth(1), Some(6));
    assert_eq!(it.next_back(), Some(9));
    assert_eq!(it.next(), Some(7));
    assert_eq!(it.next(), None);
    assert_eq!(it.next_back(), None);
    assert_eq!(it.size_hint(), (0, Some(0)));
    assert_eq!(
        l.logical_offsets().rev().collect::<Vec<_>>(),
        vec![11, 9, 7, 6, 4, 2]
    );
    assert_eq!(l.logical_offsets().nth(usize::MAX), None);
    assert!(matches!(l.index_offset(&[2, 0]), Err(Error::Bounds(_))));
    assert!(matches!(l.index_offset(&[0, 3]), Err(Error::Bounds(_))));
    assert!(matches!(l.index_offset(&[0]), Err(Error::Shape(_))));
}

#[test]
fn permutation_properties_all_small_ranks() {
    // Independent logical index enumeration for all axis permutations.
    for rank in 0..=4 {
        for shape in all_shapes(rank, &[0, 1, 2]) {
            let data = values(&shape);
            let source = Tensor::from_f64(data.clone(), &shape).unwrap();
            for axes in all_permutations(rank) {
                let view = source.permute(&axes).unwrap();
                assert!(view.shares_storage(&source));
                let expected_shape: Vec<_> = axes.iter().map(|&axis| shape[axis]).collect();
                assert_eq!(view.shape(), expected_shape);
                let expected: Vec<_> = all_indices(&expected_shape)
                    .iter()
                    .map(|dst| {
                        let mut original = vec![0; rank];
                        for (dst_index, &src_axis) in axes.iter().enumerate() {
                            original[src_axis] = dst[dst_index];
                        }
                        data[row_major_index(&shape, &original)]
                    })
                    .collect();
                assert_eq!(view.to_vec_f64().unwrap(), expected, "{shape:?} {axes:?}");
                let materialized = view.contiguous().unwrap();
                assert!(materialized.is_contiguous());
                assert_eq!(materialized.to_vec_f64().unwrap(), expected);
            }
        }
    }
}

#[test]
fn slice_properties_all_positive_steps() {
    for shape in all_shapes(3, &[0, 1, 2, 3]) {
        let data = values(&shape);
        let source = Tensor::from_f64(data.clone(), &shape).unwrap();
        for axis in 0..shape.len() {
            for start in 0..=shape[axis] {
                for end in start..=shape[axis] {
                    for step in 1..=4 {
                        let selected: Vec<_> = (start..end).step_by(step).collect();
                        let mut result_shape = shape.clone();
                        result_shape[axis] = selected.len();
                        let view = source.slice(axis, start, end, step).unwrap();
                        assert_eq!(view.shape(), result_shape);
                        assert!(view.shares_storage(&source));
                        let expected: Vec<_> = all_indices(&result_shape)
                            .into_iter()
                            .map(|mut index| {
                                index[axis] = selected[index[axis]];
                                data[row_major_index(&shape, &index)]
                            })
                            .collect();
                        assert_eq!(
                            view.to_vec_f64().unwrap(),
                            expected,
                            "{shape:?} axis {axis} {start}..{end}/{step}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn broadcasting_properties_and_empty_dimensions() {
    let shapes = [vec![], vec![1], vec![0], vec![2], vec![1, 2], vec![2, 1]];
    let targets = [
        vec![],
        vec![0],
        vec![1],
        vec![2],
        vec![0, 2],
        vec![2, 2],
        vec![3, 1, 2],
        vec![3, 2, 2],
    ];
    for shape in &shapes {
        let data = values(shape);
        let source = Tensor::from_f64(data.clone(), shape).unwrap();
        for target in &targets {
            let compatible = target.len() >= shape.len()
                && shape
                    .iter()
                    .rev()
                    .zip(target.iter().rev())
                    .all(|(&a, &b)| a == b || a == 1);
            let result = source.broadcast_to(target);
            if !compatible {
                assert!(
                    matches!(result, Err(Error::Shape(_))),
                    "{shape:?} -> {target:?}"
                );
                continue;
            }
            let view = result.unwrap();
            assert!(view.shares_storage(&source));
            assert_eq!(view.shape(), target);
            let prefix = target.len() - shape.len();
            let expected: Vec<_> = all_indices(target)
                .iter()
                .map(|idx| {
                    let input: Vec<_> = shape
                        .iter()
                        .enumerate()
                        .map(|(i, &dim)| if dim == 1 { 0 } else { idx[prefix + i] })
                        .collect();
                    data[row_major_index(shape, &input)]
                })
                .collect();
            assert_eq!(
                view.to_vec_f64().unwrap(),
                expected,
                "{shape:?}->{target:?}"
            );
        }
    }
}

#[test]
fn giant_broadcast_has_small_physical_storage_and_checked_copy() {
    let a = Tensor::from_f64(vec![2.5], &[]).unwrap();
    let b = a.broadcast_to(&[usize::MAX]).unwrap();
    assert_eq!(b.numel(), usize::MAX);
    assert_eq!(b.storage_bytes(), 8);
    assert_eq!(b.logical_bytes(), Err(Error::Overflow));
    assert!(b.shares_storage(&a));
    assert_eq!(b.get_linear_f64(usize::MAX - 1), Ok(2.5));
    assert_eq!(b.layout().logical_offsets().nth(usize::MAX - 1), Some(0));
    assert!(matches!(b.to_vec_f64(), Err(Error::Overflow)));
    assert!(matches!(b.contiguous(), Err(Error::Overflow)));
}

#[test]
fn composed_views_share_storage_and_read_expected_values() {
    let source = Tensor::from_f32((0..24).map(|n| n as f32).collect(), &[2, 3, 4]).unwrap();
    let view = source
        .slice(1, 1, 3, 1)
        .unwrap()
        .slice(2, 0, 4, 2)
        .unwrap()
        .permute(&[2, 0, 1])
        .unwrap();
    // [c, a, b] where c = [0,2], a = [0,1], b = [1,2].
    assert_eq!(view.shape(), &[2, 2, 2]);
    assert_eq!(
        view.to_vec_f32().unwrap(),
        vec![4., 8., 16., 20., 6., 10., 18., 22.]
    );
    assert!(view.shares_storage(&source));
    assert_eq!(view.storage_bytes(), source.storage_bytes());
    assert_eq!(view.logical_bytes(), Ok(32));
    assert_eq!(view.as_f32_slice().unwrap(), None);
    let materialized = view.contiguous().unwrap();
    assert!(!materialized.shares_storage(&view));
    assert_eq!(materialized.strides(), &[4, 2, 1]);
    assert_eq!(
        materialized.as_f32_slice().unwrap().unwrap(),
        &[4., 8., 16., 20., 6., 10., 18., 22.]
    );
    drop(source);
    assert_eq!(view.get_f64(&[1, 1, 1]), Ok(22.0));
}

#[test]
fn reshape_requires_contiguous_logical_order_and_preserves_count() {
    let t = Tensor::from_f64(vec![0., 1., 2., 3., 4., 5.], &[2, 3]).unwrap();
    let a = t.reshape(&[3, 2]).unwrap();
    assert!(a.shares_storage(&t));
    assert_eq!(a.strides(), &[2, 1]);
    let b = t.transpose(0, 1).unwrap();
    assert!(matches!(b.reshape(&[6]), Err(Error::InvalidArgument(_))));
    let c = b.contiguous().unwrap().reshape(&[6]).unwrap();
    assert_eq!(c.to_vec_f64().unwrap(), vec![0., 3., 1., 4., 2., 5.]);
    assert!(matches!(t.reshape(&[4]), Err(Error::Shape(_))));
    let flat_slice = t.slice(0, 1, 2, 1).unwrap();
    assert!(flat_slice.is_contiguous());
    let flat = flat_slice.reshape(&[3]).unwrap();
    assert!(flat.shares_storage(&t));
    assert_eq!(flat.as_f64_slice().unwrap().unwrap(), &[3., 4., 5.]);
}

#[test]
fn invalid_axes_and_slices_are_typed_errors() {
    let t = Tensor::ones(&[3, 4], DType::F32).unwrap();
    assert!(matches!(t.permute(&[0]), Err(Error::Shape(_))));
    assert!(matches!(t.permute(&[0, 0]), Err(Error::InvalidArgument(_))));
    assert!(matches!(t.permute(&[0, 2]), Err(Error::Bounds(_))));
    assert!(matches!(t.transpose(0, 3), Err(Error::Bounds(_))));
    assert!(matches!(t.slice(2, 0, 1, 1), Err(Error::Bounds(_))));
    assert!(matches!(t.slice(1, 3, 2, 1), Err(Error::Bounds(_))));
    assert!(matches!(t.slice(1, 0, 5, 1), Err(Error::Bounds(_))));
    assert!(matches!(
        t.slice(1, 0, 1, 0),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(
        t.slice(0, 2, 3, usize::MAX).unwrap().to_vec_f32().unwrap(),
        vec![1.; 4]
    );
}

#[test]
fn cast_preserves_floating_spec_and_original_storage() {
    let source = Tensor::from_f64(
        vec![
            16_777_217.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1e100,
        ],
        &[2, 3],
    )
    .unwrap();
    let cast = source.cast(DType::F32).unwrap();
    let v = cast.to_vec_f32().unwrap();
    assert_eq!(v[0], 16_777_216.0_f32);
    assert_eq!(v[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(v[2], f32::INFINITY);
    assert_eq!(v[3], f32::NEG_INFINITY);
    assert!(v[4].is_nan());
    assert_eq!(v[5], f32::INFINITY);
    assert!(!cast.shares_storage(&source));
    assert!(source.cast(DType::F64).unwrap().shares_storage(&source));
    assert_eq!(source.get_linear_f64(0), Ok(16_777_217.0));
    assert_eq!(
        cast.cast(DType::F64).unwrap().get_linear_f64(0),
        Ok(16_777_216.0)
    );
    let transposed_cast = source.transpose(0, 1).unwrap().cast(DType::F32).unwrap();
    assert_eq!(transposed_cast.shape(), &[3, 2]);
    assert!(transposed_cast.is_contiguous());
    assert_eq!(transposed_cast.get_f64(&[0, 0]), Ok(16_777_216.0));
    assert_eq!(transposed_cast.get_f64(&[0, 1]), Ok(f64::NEG_INFINITY));
}

#[test]
fn shared_immutable_view_is_send_sync_and_outlives_original() {
    fn check_send_sync<T: Send + Sync>() {}
    check_send_sync::<Tensor>();
    let source = Tensor::from_f64(vec![1., 2., 3., 4.], &[2, 2]).unwrap();
    let view = source.transpose(0, 1).unwrap();
    let cloned = view.clone();
    assert!(cloned.shares_storage(&source));
    drop(source);
    let handle = std::thread::spawn(move || cloned.to_vec_f64().unwrap());
    assert_eq!(handle.join().unwrap(), vec![1., 3., 2., 4.]);
    assert_eq!(view.to_vec_f64().unwrap(), vec![1., 3., 2., 4.]);
}

//! Integration tests for the `layout` module: `Shape`, `Layout`, and
//! `LayoutError`.
//!
//! Strategies in play:
//! - property-based invariants via `proptest` (offset/indices round-trips,
//!   transforms preserve size, checked/unchecked agreement)
//! - table-driven cross-consistency between `Layout::offset_of`, `offsets`,
//!   and `indices`
//! - targeted edge-case, error-variant, and `#[should_panic]` tests
//! - compile-time trait assertions via `static_assertions`
//!
//! Deliberately *not* tested: `#[derive]`d std impls (`Debug`, `Clone`,
//! `PartialEq`, `Eq`, `Hash`).

use proptest::prelude::*;
use static_assertions::{assert_impl_all, assert_not_impl_any};

use gradix_core::layout::{Layout, LayoutError, Shape};

// ---------------------------------------------------------------------------
// Compile-time trait surface
// ---------------------------------------------------------------------------

mod traits_at_compile_time {
    use super::*;

    assert_impl_all!(Shape: Send, Sync);
    assert_impl_all!(Layout: Send, Sync);
    assert_impl_all!(LayoutError: Send, Sync, std::error::Error);

    // Shape and Layout are plain values, never references or threads by nature.
    assert_not_impl_any!(Shape: Copy);
    assert_not_impl_any!(Layout: Copy);
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

#[test]
fn shape_basics() {
    let s = Shape::new([2, 3, 4]).unwrap();
    assert_eq!(s.dims(), &[2, 3, 4]);
    assert_eq!(s.size(), 24);
    assert_eq!(s.rank(), 3);
    assert!(!s.is_scalar());
    assert!(!s.is_empty());
}

#[test]
fn shape_scalar_and_empty() {
    assert!(Shape::new([]).unwrap().is_scalar());
    assert_eq!(Shape::new([]).unwrap().size(), 1);
    assert!(!Shape::new([]).unwrap().is_empty());

    // A zero dimension makes the whole shape empty.
    let s = Shape::new([3, 0, 5]).unwrap();
    assert_eq!(s.size(), 0);
    assert!(s.is_empty());
    assert!(!s.is_scalar());
}

#[test]
fn shape_overflow_is_rejected() {
    // The product overflows usize.
    let err = Shape::new([usize::MAX, usize::MAX]).unwrap_err();
    assert!(matches!(err, LayoutError::Overflow { .. }));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn shape_size_is_product(dims in proptest::collection::vec(0usize..100usize, 0..6)) {
        // Small dims avoid overflow so `Shape::new` always succeeds.
        let s = Shape::new(dims.clone()).unwrap();
        let expected: usize = dims.iter().copied().product();
        prop_assert_eq!(s.size(), expected);
        prop_assert_eq!(s.dims(), dims.as_slice());
        prop_assert_eq!(s.rank(), dims.len());
    }

    #[test]
    fn shape_rank_ge_zero(dims in proptest::collection::vec(0usize..8usize, 0..4)) {
        let s = Shape::new(dims).unwrap();
        prop_assert!(s.rank() <= 4);
    }
}

// ---------------------------------------------------------------------------
// Layout construction and introspection
// ---------------------------------------------------------------------------

#[test]
fn contiguous_layout_has_row_major_strides() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    assert_eq!(layout.shape().dims(), &[2, 3, 4]);
    // Row-major: last axis stride 1, then 4, then 12.
    assert_eq!(layout.strides(), &[12, 4, 1]);
    assert_eq!(layout.offset(), 0);
    assert_eq!(layout.size(), 24);
    assert_eq!(layout.rank(), 3);
    assert!(layout.is_contiguous());
    assert!(!layout.is_broadcast());
}

#[test]
fn scalar_layout() {
    let layout = Layout::contiguous(Shape::new([]).unwrap());
    assert_eq!(layout.rank(), 0);
    assert_eq!(layout.size(), 1);
    assert!(layout.strides().is_empty());
    assert!(layout.is_contiguous());
    assert!(layout.is_scalar());
    assert_eq!(layout.offset_of(&[]).unwrap(), 0);
}

#[test]
fn from_parts_accepts_non_contiguous() {
    let layout = Layout::from_parts(
        Shape::new([2, 3]).unwrap(),
        vec![1, 2], // column-major (Fortran-like)
        0,
    )
    .unwrap();
    assert!(!layout.is_contiguous());
    assert_eq!(layout.strides(), &[1, 2]);
}

#[test]
fn from_parts_rejects_wrong_stride_count() {
    let err = Layout::from_parts(Shape::new([2, 3]).unwrap(), vec![4], 0).unwrap_err();
    assert!(matches!(
        err,
        LayoutError::StridesLenMismatch {
            expected: 2,
            actual: 1
        }
    ));
}

// ---------------------------------------------------------------------------
// offset_of / offsets / indices consistency
// ---------------------------------------------------------------------------

#[test]
fn offset_of_manual() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    // offset = offset + i2*4 + i1*1 + i0*0 wait, strides [12,4,1].
    assert_eq!(layout.offset_of(&[0, 0, 0]).unwrap(), 0);
    assert_eq!(layout.offset_of(&[0, 0, 1]).unwrap(), 1);
    assert_eq!(layout.offset_of(&[0, 1, 0]).unwrap(), 4);
    assert_eq!(layout.offset_of(&[1, 0, 0]).unwrap(), 12);
    assert_eq!(layout.offset_of(&[1, 2, 3]).unwrap(), 12 + 8 + 3);
}

#[test]
fn offset_of_rejects_bad_rank() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let err = layout.offset_of(&[0]).unwrap_err();
    assert!(matches!(
        err,
        LayoutError::BadIndexRank {
            expected: 2,
            actual: 1
        }
    ));
}

#[test]
fn offset_of_rejects_out_of_bounds() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let err = layout.offset_of(&[0, 3]).unwrap_err();
    assert!(matches!(
        err,
        LayoutError::IndexOutOfBound {
            axis: 1,
            index: 3,
            size: 3
        }
    ));
}

#[test]
fn offsets_is_row_major_permutation() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let offsets: Vec<usize> = layout.offsets().collect();
    assert_eq!(offsets, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn offsets_agrees_with_indices_and_offset_of() {
    let layout = Layout::contiguous(Shape::new([3, 4, 5]).unwrap());

    let offsets: Vec<usize> = layout.offsets().collect();
    let indices: Vec<Vec<usize>> = layout.indices().collect();

    assert_eq!(offsets.len(), layout.size());
    assert_eq!(indices.len(), layout.size());

    for (offset, idx) in offsets.iter().zip(&indices) {
        assert_eq!(*offset, layout.offset_of(idx).unwrap());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn offsets_len_equals_size(dims in proptest::collection::vec(1usize..6usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        prop_assert_eq!(layout.offsets().count(), layout.size());
        prop_assert_eq!(layout.indices().count(), layout.size());
    }

    #[test]
    fn offsets_are_unique_and_in_bounds(dims in proptest::collection::vec(1usize..6usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let offsets: Vec<usize> = layout.offsets().collect();
        let mut sorted = offsets.clone();
        sorted.sort_unstable();
        sorted.dedup();
        prop_assert_eq!(sorted.len(), offsets.len(), "offsets must be unique");

        // Contiguous layouts index a dense linear buffer.
        let max_offset = offsets.iter().copied().max().unwrap_or(0);
        prop_assert_eq!(max_offset, layout.size() - 1);
    }

    #[test]
    fn offset_of_unchecked_agrees_when_valid(
        dims in proptest::collection::vec(1usize..5usize, 1..4)
    ) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        for idx in layout.indices() {
            let checked = layout.offset_of(&idx).unwrap();
            let unchecked = unsafe { layout.offset_of_unchecked(&idx) };
            prop_assert_eq!(checked, unchecked);
        }
    }

    #[test]
    fn offsets_unchecked_agrees(dims in proptest::collection::vec(1usize..6usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let a: Vec<usize> = layout.offsets().collect();
        let b: Vec<usize> = unsafe { layout.offsets_unchecked().collect() };
        prop_assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------------------
// offsets: non-contiguous, broadcast, sliced, and overflow paths
// ---------------------------------------------------------------------------

#[test]
fn offsets_transposed_matches_offset_of() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let t = layout.transpose(0, 1).unwrap();
    assert!(!t.is_contiguous());

    let offsets: Vec<usize> = t.offsets().collect();
    let indices: Vec<Vec<usize>> = t.indices().collect();
    assert_eq!(offsets.len(), t.size());

    for (offset, idx) in offsets.iter().zip(&indices) {
        assert_eq!(*offset, t.offset_of(idx).unwrap());
    }
}

#[test]
fn offsets_broadcast_repeats_stride_zero() {
    // Broadcasting [3] -> [2, 3] gives strides [0, 1]: the single row's offsets
    // repeat for every leading-axis element.
    let src = Layout::contiguous(Shape::new([3]).unwrap());
    let b = src.broadcast(Shape::new([2, 3]).unwrap()).unwrap();
    assert_eq!(b.strides(), &[0, 1]);

    let offsets: Vec<usize> = b.offsets().collect();
    assert_eq!(offsets, vec![0, 1, 2, 0, 1, 2]);
}

#[test]
fn offsets_sliced_shifts_by_offset() {
    let layout = Layout::contiguous(Shape::new([3, 4]).unwrap());
    let s = layout.slice(&[1..2, 0..4]).unwrap();
    assert_eq!(s.offset(), 4);

    assert_eq!(s.offsets().collect::<Vec<_>>(), vec![4, 5, 6, 7]);
}

#[test]
fn offsets_scalar_and_empty() {
    let scalar = Layout::contiguous(Shape::new([]).unwrap());
    assert_eq!(scalar.offsets().collect::<Vec<_>>(), vec![0]);

    let empty = Layout::contiguous(Shape::new([3, 0]).unwrap());
    assert_eq!(empty.offsets().collect::<Vec<_>>(), Vec::<usize>::new());
}

#[test]
fn offsets_size_hint_is_exact() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let mut it = layout.offsets();
    assert_eq!(it.size_hint(), (6, Some(6)));
    let _ = it.next();
    assert_eq!(it.size_hint(), (5, Some(5)));
}

#[test]
#[should_panic(expected = "offset arithmetic overflowed usize")]
fn offsets_panics_on_overflow() {
    // A contiguous size-2 layout starting at `usize::MAX`: the second element
    // would overflow `usize`.
    let layout = Layout::from_parts(Shape::new([2]).unwrap(), vec![1], usize::MAX).unwrap();
    let _: Vec<usize> = layout.offsets().collect();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn offsets_transposed_agree_with_offset_of(
        dims in proptest::collection::vec(1usize..6usize, 2..4)
    ) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let rank = layout.rank();
        let t = layout.transpose(0, rank - 1).unwrap();

        let offsets: Vec<usize> = t.offsets().collect();
        let indices: Vec<Vec<usize>> = t.indices().collect();
        prop_assert_eq!(offsets.len(), t.size());

        for (offset, idx) in offsets.iter().zip(&indices) {
            prop_assert_eq!(*offset, t.offset_of(idx).unwrap());
        }
    }

    #[test]
    fn offsets_unchecked_agree_for_transposed(
        dims in proptest::collection::vec(1usize..6usize, 2..4)
    ) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let rank = layout.rank();
        let t = layout.transpose(0, rank - 1).unwrap();

        let a: Vec<usize> = t.offsets().collect();
        let b: Vec<usize> = unsafe { t.offsets_unchecked().collect() };
        prop_assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------------------
// Broadcasting
// ---------------------------------------------------------------------------

#[test]
fn broadcast_expands_leading_dims() {
    let src = Layout::contiguous(Shape::new([3]).unwrap());
    let target = Shape::new([4, 3]).unwrap();
    let b = src.broadcast(target).unwrap();
    assert_eq!(b.shape().dims(), &[4, 3]);
    // Leading dim expanded with stride 0; trailing inherits stride 1.
    assert_eq!(b.strides(), &[0, 1]);
    assert!(b.is_broadcast());
    assert!(!b.is_contiguous());
}

#[test]
fn broadcast_size_one_dim() {
    let src = Layout::contiguous(Shape::new([1, 3]).unwrap());
    let b = src.broadcast(Shape::new([5, 3]).unwrap()).unwrap();
    assert_eq!(b.strides(), &[0, 1]);

    let src = Layout::contiguous(Shape::new([5, 1]).unwrap());
    let b = src.broadcast(Shape::new([5, 3]).unwrap()).unwrap();
    assert_eq!(b.strides(), &[1, 0]);
}

#[test]
fn broadcast_identical_is_not_broadcast() {
    let src = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let b = src.broadcast(Shape::new([2, 3]).unwrap()).unwrap();
    assert_eq!(b.strides(), &[3, 1]);
    assert!(!b.is_broadcast());
    assert!(b.is_contiguous());
}

#[test]
fn broadcast_rejects_incompatible() {
    let src = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let err = src.broadcast(Shape::new([5, 3]).unwrap()).unwrap_err();
    assert!(matches!(
        err,
        LayoutError::BroadcastIncompatible {
            axis: 0,
            dim: 2,
            other: 5
        }
    ));
}

#[test]
fn broadcast_rejects_fewer_dims() {
    let src = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let err = src.broadcast(Shape::new([3, 4]).unwrap()).unwrap_err();
    assert!(matches!(err, LayoutError::BroadcastIncompatible { .. }));
}

#[test]
fn broadcast_pair_common_shape() {
    let a = Layout::contiguous(Shape::new([1, 3]).unwrap());
    let b = Layout::contiguous(Shape::new([2, 1]).unwrap());

    let (a, b, common) = a.broadcast_pair(&b).unwrap();
    assert_eq!(common.dims(), &[2, 3]);
    // a broadcast [1,3] -> [0,1]; b broadcast [2,1] -> [1,0].
    assert_eq!(a.strides(), &[0, 1]);
    assert_eq!(b.strides(), &[1, 0]);
}

#[test]
fn broadcast_pair_expands_leading_dims() {
    let a = Layout::contiguous(Shape::new([3]).unwrap());
    let b = Layout::contiguous(Shape::new([4, 3]).unwrap());

    let (a, b, common) = a.broadcast_pair(&b).unwrap();
    assert_eq!(common.dims(), &[4, 3]);
    assert_eq!(a.strides(), &[0, 1]);
    assert_eq!(b.strides(), &[3, 1]);
}

#[test]
fn broadcast_pair_identical_is_contiguous() {
    let a = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let b = Layout::contiguous(Shape::new([2, 3]).unwrap());

    let (ba, bb, common) = a.broadcast_pair(&b).unwrap();
    assert_eq!(common.dims(), &[2, 3]);
    assert!(ba.is_contiguous());
    assert!(bb.is_contiguous());
}

#[test]
fn broadcast_pair_rejects_incompatible() {
    let a = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let b = Layout::contiguous(Shape::new([5, 3]).unwrap());
    assert!(matches!(
        a.broadcast_pair(&b).unwrap_err(),
        LayoutError::BroadcastIncompatible { .. }
    ));
}

#[test]
fn broadcast_pair_supports_scalar() {
    let a = Layout::contiguous(Shape::new([]).unwrap());
    let b = Layout::contiguous(Shape::new([2, 3]).unwrap());

    let (ba, _bb, common) = a.broadcast_pair(&b).unwrap();
    assert_eq!(common.dims(), &[2, 3]);
    // Scalar broadcasts to every element with all-zero strides.
    assert_eq!(ba.strides(), &[0, 0]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn broadcast_pair_is_symmetric(
        da in proptest::collection::vec(1usize..4usize, 1..3),
        db in proptest::collection::vec(1usize..4usize, 1..3),
    ) {
        let a = Layout::contiguous(Shape::new(da).unwrap());
        let b = Layout::contiguous(Shape::new(db).unwrap());

        let result = a.broadcast_pair(&b);
        let rev = b.broadcast_pair(&a);

        match (result, rev) {
            (Ok((_, _, ca)), Ok((_, _, cb))) => prop_assert_eq!(ca, cb),
            (Err(_), Err(_)) => (),
            _ => panic!("broadcast_pair must be symmetric"),
        }
    }

    #[test]
    fn broadcast_pair_result_shape_is_superset(
        da in proptest::collection::vec(1usize..4usize, 1..3),
        db in proptest::collection::vec(1usize..4usize, 1..3),
    ) {
        let a = Layout::contiguous(Shape::new(da).unwrap());
        let b = Layout::contiguous(Shape::new(db).unwrap());

        if let Ok((ba, bb, common)) = a.broadcast_pair(&b) {
            // The common shape's element count is >= each operand's.
            prop_assert!(common.size() >= a.size());
            prop_assert!(common.size() >= b.size());
            prop_assert_eq!(ba.shape(), &common);
            prop_assert_eq!(bb.shape(), &common);
        }
    }
}

// ---------------------------------------------------------------------------
// permute / transpose
// ---------------------------------------------------------------------------

#[test]
fn transpose_swaps_strides_and_dims() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let t = layout.transpose(0, 1).unwrap();
    assert_eq!(t.shape().dims(), &[3, 2]);
    assert_eq!(t.strides(), &[1, 3]);
    assert!(!t.is_contiguous());
}

#[test]
fn transpose_invalid_axis() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    assert!(matches!(
        layout.transpose(0, 2).unwrap_err(),
        LayoutError::BadAxis { axis: 2, rank: 2 }
    ));
}

#[test]
fn permute_full() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let p = layout.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape().dims(), &[4, 2, 3]);
    assert_eq!(p.strides(), &[1, 12, 4]);
}

#[test]
fn permute_rejects_bad_permutation() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    // wrong length
    assert!(matches!(
        layout.permute(&[0]).unwrap_err(),
        LayoutError::BadPermutation { .. }
    ));
    // duplicate
    assert!(matches!(
        layout.permute(&[0, 0]).unwrap_err(),
        LayoutError::BadPermutation { .. }
    ));
    // out of range
    assert!(matches!(
        layout.permute(&[0, 2]).unwrap_err(),
        LayoutError::BadPermutation { .. }
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn transpose_roundtrip(dims in proptest::collection::vec(1usize..5usize, 2..4), a: usize, b: usize) {
        let s = Shape::new(dims).unwrap();
        let rank = s.rank();
        let a = a % rank;
        let b = b % rank;
        let layout = Layout::contiguous(s);
        let t = layout.transpose(a, b).unwrap();
        let back = t.transpose(a, b).unwrap();
        prop_assert_eq!(back.shape().dims(), layout.shape().dims());
        prop_assert_eq!(back.strides(), layout.strides());
        prop_assert_eq!(t.size(), layout.size());
    }

    #[test]
    fn permute_preserves_size(dims in proptest::collection::vec(1usize..5usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let rank = layout.rank();
        // A fixed cyclic shift is always a valid permutation.
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.rotate_left(1);
        if !perm.is_empty() {
            let p = layout.permute(&perm).unwrap();
            prop_assert_eq!(p.size(), layout.size());
        }
    }
}

// ---------------------------------------------------------------------------
// squeeze / unsqueeze
// ---------------------------------------------------------------------------

#[test]
fn squeeze_drops_all_size_one_dims() {
    let layout = Layout::contiguous(Shape::new([1, 3, 1, 4]).unwrap());
    let s = layout.squeeze();
    assert_eq!(s.shape().dims(), &[3, 4]);
    assert_eq!(s.size(), layout.size());
}

#[test]
fn squeeze_axis_targets_one_dim() {
    let layout = Layout::contiguous(Shape::new([1, 3, 1]).unwrap());
    let s = layout.squeeze_axis(0).unwrap();
    assert_eq!(s.shape().dims(), &[3, 1]);
}

#[test]
fn squeeze_axis_rejects_non_singleton() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let err = layout.squeeze_axis(0).unwrap_err();
    assert!(matches!(
        err,
        LayoutError::SqueezeNonSingleton { axis: 0, dim: 2 }
    ));
}

#[test]
fn unsqueeze_inserts_singleton() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let u = layout.unsqueeze(1).unwrap();
    assert_eq!(u.shape().dims(), &[2, 1, 3]);
    assert_eq!(u.size(), layout.size());
    // Inserted dim has stride 1; surrounding strides shift right and shrink.
    assert_eq!(u.strides(), &[3, 1, 1]);
}

#[test]
fn unsqueeze_at_end_is_allowed() {
    let layout = Layout::contiguous(Shape::new([2]).unwrap());
    // rank 1, so the max valid `axis` is 1 (appends after the last axis).
    let u = layout.unsqueeze(1).unwrap();
    assert_eq!(u.shape().dims(), &[2, 1]);
}

#[test]
fn unsqueeze_beyond_rank_plus_one_rejected() {
    let layout = Layout::contiguous(Shape::new([2]).unwrap());
    assert!(matches!(
        layout.unsqueeze(3).unwrap_err(),
        LayoutError::BadAxis { axis: 3, rank: 1 }
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn squeeze_size_invariant(dims in proptest::collection::vec(1usize..4usize, 1..5)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        prop_assert_eq!(layout.squeeze().size(), layout.size());
        // Squeezing is idempotent.
        prop_assert_eq!(layout.squeeze().squeeze().size(), layout.size());
    }

    #[test]
    fn unsqueeze_size_invariant(dims in proptest::collection::vec(1usize..4usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims.clone()).unwrap());
        let rank = dims.len();
        for axis in 0..=rank {
            let u = layout.unsqueeze(axis).unwrap();
            prop_assert_eq!(u.size(), layout.size());
            prop_assert_eq!(u.shape().dims()[axis], 1);
        }
    }
}

// ---------------------------------------------------------------------------
// slice / index
// ---------------------------------------------------------------------------

#[test]
fn slice_shrinks_shape_and_shifts_offset() {
    // [2, 3, 4] contiguous, strides [12, 4, 1].
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let s = layout.slice(&[1..2, 0..2, 1..3]).unwrap();
    assert_eq!(s.shape().dims(), &[1, 2, 2]);
    assert_eq!(s.strides(), &[12, 4, 1]);
    // offset = 0 + 1*12 + 0*4 + 1*1 = 13.
    assert_eq!(s.offset(), 13);
    assert_eq!(s.size(), 4);
}

#[test]
fn slice_rejects_out_of_bounds_range() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    assert!(matches!(
        layout.slice(&[0..3, 0..1]).unwrap_err(),
        LayoutError::IndexOutOfBound { .. }
    ));
}

#[test]
fn index_drops_axis() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let v = layout.index(1, 2).unwrap();
    assert_eq!(v.shape().dims(), &[2, 4]);
    assert_eq!(v.strides(), &[12, 1]);
    assert_eq!(v.offset(), 2 * 4);
    assert_eq!(v.size(), 8);
}

#[test]
fn index_rejects_out_of_bounds() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    assert!(matches!(
        layout.index(0, 2).unwrap_err(),
        LayoutError::IndexOutOfBound {
            axis: 0,
            index: 2,
            size: 2
        }
    ));
}

#[test]
fn index_rejects_bad_axis() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    assert!(matches!(
        layout.index(2, 0).unwrap_err(),
        LayoutError::BadAxis { axis: 2, rank: 2 }
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn slice_size_matches_range_product(
        dims in proptest::collection::vec(2usize..6usize, 1..4)
    ) {
        let layout = Layout::contiguous(Shape::new(dims.clone()).unwrap());
        let ranges: Vec<std::ops::Range<usize>> = dims
            .iter()
            .map(|&d| 0..d / 2)
            .collect();
        let s = layout.slice(&ranges).unwrap();
        let expected: usize = ranges.iter().map(|r| r.end - r.start).product();
        prop_assert_eq!(s.size(), expected);
    }

    #[test]
    fn index_reduces_rank(dims in proptest::collection::vec(2usize..5usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims.clone()).unwrap());
        for (axis, &dim) in dims.iter().enumerate() {
            let v = layout.index(axis, 0).unwrap();
            prop_assert_eq!(v.rank(), layout.rank() - 1);
            prop_assert_eq!(v.size(), layout.size() / dim);
        }
    }
}

// ---------------------------------------------------------------------------
// reshape / flatten / as_contiguous
// ---------------------------------------------------------------------------

#[test]
fn reshape_contiguous_reinterprets() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let r = layout.reshape([4, 6]).unwrap();
    assert_eq!(r.shape().dims(), &[4, 6]);
    assert_eq!(r.size(), layout.size());
    assert!(r.is_contiguous());
}

#[test]
fn reshape_non_contiguous_is_rejected() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let t = layout.transpose(0, 1).unwrap();
    assert!(matches!(
        t.reshape([1, 6]).unwrap_err(),
        LayoutError::NotContiguous
    ));
}

#[test]
fn flatten_collapses_to_1d() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let f = layout.flatten().unwrap();
    assert_eq!(f.shape().dims(), &[24]);
    assert_eq!(f.size(), layout.size());
}

#[test]
fn flatten_from_splits_at_axis() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    let f = layout.flatten_from(1).unwrap();
    assert_eq!(f.shape().dims(), &[2, 12]);
}

#[test]
fn as_contiguous_returns_self_when_contiguous() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    assert_eq!(layout.as_contiguous(), layout);
}

#[test]
fn as_contiguous_normalizes_non_contiguous() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let t = layout.transpose(0, 1).unwrap();
    let c = t.as_contiguous();
    assert!(c.is_contiguous());
    assert_eq!(c.shape(), t.shape());
    assert_ne!(c.strides(), t.strides());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn reshape_roundtrip(dims in proptest::collection::vec(1usize..6usize, 1..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let flat = layout.flatten().unwrap();
        // Flatten then reshape back to the original shape.
        let back = flat.reshape(layout.shape().dims()).unwrap();
        prop_assert_eq!(back.shape().dims(), layout.shape().dims());
        prop_assert_eq!(back.size(), layout.size());
    }

    #[test]
    fn as_contiguous_preserves_shape(dims in proptest::collection::vec(1usize..5usize, 2..4)) {
        let layout = Layout::contiguous(Shape::new(dims).unwrap());
        let rank = layout.rank();
        let t = layout.transpose(0, rank - 1).unwrap();
        let c = t.as_contiguous();
        prop_assert_eq!(c.shape(), t.shape());
        prop_assert!(c.is_contiguous());
    }
}

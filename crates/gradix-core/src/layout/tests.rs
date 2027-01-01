//! In-module unit tests for the private [`Offsets`] iterator.
//!
//! These cover the contracts that cannot be exercised through the public
//! [`Layout::offsets`]/[`Layout::offsets_unchecked`] API (which returns an
//! opaque `impl Iterator`), notably the exact-size and `size_hint` behavior
//! and the checked/unchecked arithmetic split. Behavioral cross-checks against
//! `offset_of`/`indices` live in `crates/gradix-core/tests/layout/main.rs`.

use super::offsets::Offsets;
use super::{Layout, Shape};

/// Collect a checked iterator over the given layout.
fn collect_checked(layout: &Layout) -> Vec<usize> {
    Offsets::<true>::new(layout).collect()
}

/// Collect an unchecked iterator over the given layout.
fn collect_unchecked(layout: &Layout) -> Vec<usize> {
    Offsets::<false>::new(layout).collect()
}

#[test]
fn is_an_exact_size_iterator() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let mut it = Offsets::<true>::new(&layout);

    assert_eq!(it.len(), 6);
    assert_eq!(it.size_hint(), (6, Some(6)));

    let _ = it.next();
    assert_eq!(it.len(), 5);
    assert_eq!(it.size_hint(), (5, Some(5)));

    // `len` must stay in lockstep with the remaining element count.
    while it.next().is_some() {}
    assert_eq!(it.len(), 0);
    assert_eq!(it.size_hint(), (0, Some(0)));
}

#[test]
fn checked_and_unchecked_agree_for_contiguous() {
    let layout = Layout::contiguous(Shape::new([2, 3, 4]).unwrap());
    assert_eq!(collect_checked(&layout), collect_unchecked(&layout));
    assert_eq!(
        collect_checked(&layout),
        vec![
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
        ]
    );
}

#[test]
fn checked_and_unchecked_agree_for_non_contiguous() {
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap());
    let transposed = layout.transpose(0, 1).unwrap();
    assert_eq!(collect_checked(&transposed), collect_unchecked(&transposed));
}

#[test]
fn contiguous_fast_path_respects_nonzero_offset() {
    // A contiguous layout with a non-zero offset: the fast path must yield
    // `offset`, `offset + 1`, ... rather than assuming offset 0.
    let layout = Layout::from_parts(Shape::new([3]).unwrap(), vec![1], 2).unwrap();
    assert!(layout.is_contiguous());
    assert_eq!(collect_checked(&layout), vec![2, 3, 4]);
}

#[test]
fn empty_layout_yields_nothing() {
    let layout = Layout::contiguous(Shape::new([3, 0]).unwrap());
    assert_eq!(collect_checked(&layout), Vec::<usize>::new());
    assert_eq!(collect_unchecked(&layout), Vec::<usize>::new());
}

#[test]
fn scalar_yields_single_offset() {
    let layout = Layout::contiguous(Shape::new([]).unwrap());
    assert_eq!(collect_checked(&layout), vec![0]);
}

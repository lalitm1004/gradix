//! Sanity tests for the `CpuSequential` reference backend.
//!
//! These exercise the backend trait implementations end to end: elementwise
//! arithmetic (with broadcasting), reductions, activations, comparisons, and
//! selection, all against hand-computed expected values. They intentionally
//! mirror the precondition contract: the tensor layer broadcasts layouts via
//! `Layout::broadcast_pair` before calling the backend.

use approx::assert_abs_diff_eq;

use gradix_core::backend::cpu::CpuSequential;
use gradix_core::backend::traits::{
    ActivationOps, Backend, EqOps, FloatOps, NumericOps, OrdOps, ReductionOps, SelectOps,
};
use gradix_core::layout::{Layout, Shape};

fn contiguous(dims: &[usize]) -> Layout {
    Layout::contiguous(Shape::new(dims).unwrap())
}

fn from(dims: &[usize], values: &[f32]) -> Vec<f32> {
    let layout = contiguous(dims);
    assert_eq!(layout.size(), values.len());
    <CpuSequential as Backend<f32>>::from_slice(values, &())
}

#[test]
fn elementwise_add_broadcast() {
    let a = from(&[1, 3], &[1.0, 2.0, 3.0]);
    let b = from(&[2, 3], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

    let al = contiguous(&[1, 3]);
    let bl = contiguous(&[2, 3]);
    let (al, bl, common) = al.broadcast_pair(&bl).unwrap();

    let out = <CpuSequential as NumericOps<f32>>::add(&a, &al, &b, &bl);
    assert_eq!(out, vec![11.0, 22.0, 33.0, 41.0, 52.0, 63.0]);
    assert_eq!(common.dims(), &[2, 3]);
}

#[test]
fn elementwise_mul_same_shape() {
    let a = from(&[3], &[1.0, 2.0, 3.0]);
    let b = from(&[3], &[4.0, 5.0, 6.0]);
    let al = contiguous(&[3]);

    let out = <CpuSequential as NumericOps<f32>>::mul(&a, &al, &b, &al);
    assert_eq!(out, vec![4.0, 10.0, 18.0]);
}

#[test]
fn scalar_ops() {
    let a = from(&[3], &[1.0, 2.0, 3.0]);
    let al = contiguous(&[3]);

    let out = <CpuSequential as NumericOps<f32>>::add_scalar(&a, &al, 10.0);
    assert_eq!(out, vec![11.0, 12.0, 13.0]);

    let out = <CpuSequential as NumericOps<f32>>::mul_scalar(&a, &al, 2.0);
    assert_eq!(out, vec![2.0, 4.0, 6.0]);
}

#[test]
fn sum_reduction() {
    let a = from(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let al = contiguous(&[2, 3]);

    // Sum over axis 0 -> [5, 7, 9].
    let out = <CpuSequential as ReductionOps<f32>>::sum(&a, &al, &[0]);
    assert_eq!(out, vec![5.0, 7.0, 9.0]);

    // Sum over axis 1 -> [6, 15].
    let out = <CpuSequential as ReductionOps<f32>>::sum(&a, &al, &[1]);
    assert_eq!(out, vec![6.0, 15.0]);

    // Sum over both -> [21].
    let out = <CpuSequential as ReductionOps<f32>>::sum(&a, &al, &[0, 1]);
    assert_eq!(out, vec![21.0]);
}

#[test]
fn amax_amin_reduction() {
    let a = from(&[2, 3], &[1.0, 5.0, 3.0, -2.0, 8.0, 0.0]);
    let al = contiguous(&[2, 3]);

    let max = <CpuSequential as ReductionOps<f32>>::amax(&a, &al, &[0]);
    assert_eq!(max, vec![1.0, 8.0, 3.0]);

    let min = <CpuSequential as ReductionOps<f32>>::amin(&a, &al, &[0]);
    assert_eq!(min, vec![-2.0, 5.0, 0.0]);
}

#[test]
fn mean_reduction() {
    let a = from(&[2, 2], &[1.0, 3.0, 5.0, 7.0]);
    let al = contiguous(&[2, 2]);

    let out = <CpuSequential as FloatOps<f32>>::mean(&a, &al, &[0]);
    assert_eq!(out, vec![3.0, 5.0]);
}

#[test]
fn activations() {
    let a = from(&[3], &[-2.0, 0.0, 2.0]);
    let al = contiguous(&[3]);

    let relu = <CpuSequential as ActivationOps<f32>>::relu(&a, &al);
    assert_eq!(relu, vec![0.0, 0.0, 2.0]);

    // sigmoid(x) = 1 / (1 + e^-x)
    let logistic = |x: f32| 1.0 / (1.0 + (-x).exp());
    let sig = <CpuSequential as ActivationOps<f32>>::sigmoid(&a, &al);
    assert_abs_diff_eq!(sig[0], logistic(-2.0), epsilon = 1e-6);
    assert_abs_diff_eq!(sig[1], 0.5, epsilon = 1e-6);
    assert_abs_diff_eq!(sig[2], logistic(2.0), epsilon = 1e-6);

    let silu = <CpuSequential as ActivationOps<f32>>::silu(&a, &al);
    assert_abs_diff_eq!(silu[0], -2.0 * logistic(-2.0), epsilon = 1e-6);
}

#[test]
fn softmax_over_last_axis() {
    let a = from(&[2, 3], &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    let al = contiguous(&[2, 3]);

    let out = <CpuSequential as ActivationOps<f32>>::softmax(&a, &al, &[1]);
    // Each row sums to 1.
    let row0: f32 = out[0..3].iter().sum();
    let row1: f32 = out[3..6].iter().sum();
    assert_abs_diff_eq!(row0, 1.0, epsilon = 1e-6);
    assert_abs_diff_eq!(row1, 1.0, epsilon = 1e-6);
    // The last element of each row is largest (softmax is monotonic).
    assert!(out[2] > out[0]);
    assert!(out[5] > out[3]);
}

#[test]
fn log_softmax_matches_log_of_softmax() {
    let a = from(&[3], &[1.0, 2.0, 3.0]);
    let al = contiguous(&[3]);

    let sm = <CpuSequential as ActivationOps<f32>>::softmax(&a, &al, &[0]);
    let lsm = <CpuSequential as ActivationOps<f32>>::log_softmax(&a, &al, &[0]);
    for (s, l) in sm.iter().zip(&lsm) {
        assert_abs_diff_eq!(*l, s.ln(), epsilon = 1e-6);
    }
}

#[test]
fn comparisons() {
    let a = from(&[3], &[1.0, 2.0, 3.0]);
    let b = from(&[3], &[2.0, 2.0, 2.0]);
    let al = contiguous(&[3]);

    let lt = <CpuSequential as OrdOps<f32>>::lt(&a, &al, &b, &al);
    assert_eq!(lt, vec![true, false, false]);

    let eq = <CpuSequential as EqOps<f32>>::eq(&a, &al, &b, &al);
    assert_eq!(eq, vec![false, true, false]);
}

#[test]
fn select() {
    let cond = <CpuSequential as Backend<bool>>::from_slice(&[true, false, true], &());
    let a = from(&[3], &[10.0, 20.0, 30.0]);
    let b = from(&[3], &[1.0, 2.0, 3.0]);

    let cond_l = contiguous(&[3]);
    let al = contiguous(&[3]);

    let out = <CpuSequential as SelectOps<f32>>::select(&cond, &cond_l, &a, &al, &b, &al);
    assert_eq!(out, vec![10.0, 2.0, 30.0]);
}

#[test]
fn compact_non_contiguous() {
    // Transpose a 2x3 into 3x2, then compact back to dense row-major.
    let storage = from(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let layout = contiguous(&[2, 3]);
    let transposed = layout.transpose(0, 1).unwrap();

    let compacted = <CpuSequential as Backend<f32>>::compact(&storage, transposed);
    // Row-major of the transposed 3x2 matrix: [[1,4],[2,5],[3,6]].
    assert_eq!(compacted, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

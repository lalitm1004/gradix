//! Backend traits: the device-level operations the tensor layer dispatches to.
//!
//! # The precondition contract
//!
//! Every method here assumes the tensor layer has already done the work of
//! [`Layout`]: shapes are checked, all operands are broadcast to a common
//! shape via [`Layout::broadcast_pair`], and the output's shape is whatever
//! the tensor layer decides. A backend method never returns a
//! [`LayoutError`](crate::layout::LayoutError) and never re-validates shapes;
//! it reads whatever offsets the given [`Layout`]s produce and writes a flat,
//! contiguous, row-major result. If a precondition is violated, that is a bug
//! in the tensor layer, not something a backend needs to defend against.
//!
//! # Traits
//!
//! The traits form a layered hierarchy mirroring the element type, so a
//! backend can implement exactly the operations its device supports for a
//! given dtype:
//!
//! ```text
//! Backend<T>              storage allocation and transfer
//! ├── EqOps              elementwise comparison (== !=)
//! ├── NumericOps          arithmetic (+ - * / %), in-place, matmul
//! │   ├── SignedOps        negation, sign
//! │   │   └── FloatOps      transcendental math, float mean
//! │   └── IntegerOps        bitwise and shifts
//! ├── ReductionOps        axis reductions (sum, prod, amin, amax)
//! ├── OrdOps              ordering comparisons (< <= > >=)
//! ├── FloatPredicateOps   is_nan / is_finite
//! └── SelectOps           elementwise select (condition ? a : b)
//! ```
//!
//! [`ActivationOps`] sits beside these, available for any float-capable
//! backend.

use std::fmt::Debug;

use crate::dtype::traits::{Element, Float, Integer, Numeric, Signed};
use crate::layout::Layout;

/// Identifies a backend by the device type it targets.
///
/// Implementors expose an associated [`BackendDevice::Device`] describing where
/// storage lives (for example a GPU id or a CPU thread pool). The tensor layer
/// uses this to route tensors and to know when two tensors can be combined
/// without a device transfer.
pub trait BackendDevice: Debug {
    type Device: Clone + Debug + PartialEq;
}

/// Base storage and data-movement operations for one element type `T`.
///
/// This is the entry point of the hierarchy: every operation trait extends it
/// (directly or transitively) so that a backend for `T` always knows how to
/// allocate, transfer, and inspect flat storage of `T`.
pub trait Backend<T: Element>: BackendDevice {
    /// The handle for a flat, contiguous buffer of `T` on a device.
    type Storage: Send + Debug + Clone;

    /// Allocate storage from a host slice, copying the data to `device`.
    fn from_slice(data: &[T], device: &Self::Device) -> Self::Storage;

    /// Allocate storage of `len` elements, all initialized to `value`.
    fn full(value: T, len: usize, device: &Self::Device) -> Self::Storage;

    /// Copy a device buffer back to a host `Vec<T>`.
    fn to_vec(storage: &Self::Storage) -> Vec<T>;

    /// The number of elements in a buffer.
    fn len(storage: &Self::Storage) -> usize;

    /// Produce a flat, contiguous, row-major copy of `storage` under `layout`.
    ///
    /// This is how the tensor layer materializes the canonical layout of a
    /// tensor: `layout` describes how `storage`'s elements are currently
    /// strided, and the result is the same logical tensor in contiguous order.
    fn compact(storage: &Self::Storage, layout: Layout) -> Self::Storage;
}

/// Elementwise arithmetic and shared reductions for numeric types.
///
/// Every binary method takes two operands, each described by its storage and
/// [`Layout`]. The tensor layer guarantees the two layouts have already been
/// broadcast to a common shape via [`Layout::broadcast_pair`]; the backend
/// reads both and writes a flat, contiguous, row-major result of that shape.
pub trait NumericOps<T: Numeric>: Backend<T> {
    /// Elementwise addition `a + b`.
    fn add(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise subtraction `a - b`.
    fn sub(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise multiplication `a * b`.
    fn mul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise division `a / b`.
    fn div(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise remainder `a % b`.
    fn rem(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise minimum `min(a, b)`.
    fn min(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise maximum `max(a, b)`.
    fn max(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Clamp every element to the inclusive range `[lo, hi]`.
    fn clamp(a: &Self::Storage, al: &Layout, lo: T, hi: T) -> Self::Storage;

    /// Elementwise addition by a scalar `a + s`.
    fn add_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Elementwise subtraction by a scalar `a - s`.
    fn sub_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Elementwise multiplication by a scalar `a * s`.
    fn mul_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Elementwise division by a scalar `a / s`.
    fn div_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// In-place `a += b`, writing back into `a`'s storage.
    fn add_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a -= b`.
    fn sub_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a *= b`.
    fn mul_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a /= b`.
    fn div_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a %= b`.
    fn rem_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a += s`.
    fn add_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a -= s`.
    fn sub_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a *= s`.
    fn mul_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a /= s`.
    fn div_scalar_inplace(a: &mut Self::Storage, s: T);

    /// Batched matrix multiplication.
    ///
    /// The trailing two axes of `a` and `b` are the matrix (and inner)
    /// dimensions; leading axes broadcast following the same contract as the
    /// elementwise ops.
    fn matmul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;
}

/// Axis reductions for numeric types.
///
/// Reductions collapse the given `axes`, removing them from the result; the
/// remaining axes are kept in order. The result is a flat, contiguous,
/// row-major buffer of the reduced shape. This trait is separated from
/// [`NumericOps`] because reductions have a distinct output-shape contract and
/// are a common place for backends to specialize (for example tree reductions
/// on a GPU).
pub trait ReductionOps<T: Numeric>: Backend<T> {
    /// Reduce by summing along `axes`.
    fn sum(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Reduce by multiplying along `axes`.
    fn prod(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Reduce by taking the minimum value along `axes` (PyTorch `amin`).
    ///
    /// The `amin` name disambiguates this reduction from the elementwise
    /// [`NumericOps::min`], matching PyTorch. It is the minimum *value*, not
    /// the minimum magnitude.
    fn amin(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Reduce by taking the maximum value along `axes` (PyTorch `amax`).
    ///
    /// The `amax` name disambiguates this reduction from the elementwise
    /// [`NumericOps::max`], matching PyTorch. It is the maximum *value*, not
    /// the maximum magnitude.
    fn amax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;
}

/// Signed arithmetic: negation and sign.
pub trait SignedOps<T: Signed>: NumericOps<T> {
    /// Elementwise negation `-a`.
    fn neg(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise absolute value `|a|`.
    fn abs(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise sign: `-1`, `0`, or `1`.
    fn signum(a: &Self::Storage, al: &Layout) -> Self::Storage;
}

/// Integer-specific operations: bitwise and shifts.
pub trait IntegerOps<T: Integer>: NumericOps<T> {
    /// Elementwise bitwise and. Same contract as [`NumericOps::add`].
    fn bitand(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise bitwise or. Same contract as [`NumericOps::add`].
    fn bitor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise bitwise xor. Same contract as [`NumericOps::add`].
    fn bitxor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise left shift by `shift` bits.
    fn shl(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage;

    /// Elementwise right shift by `shift` bits.
    fn shr(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage;
}

/// Floating-point transcendental math, elementwise.
pub trait FloatOps<T: Float>: SignedOps<T> {
    /// Elementwise square root.
    fn sqrt(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise reciprocal square root `1 / sqrt(a)`.
    fn rsqrt(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise natural exponential `e^a`.
    fn exp(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise natural logarithm `ln(a)`.
    fn ln(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise integer power `a^n`.
    fn powi(a: &Self::Storage, al: &Layout, n: i32) -> Self::Storage;

    /// Elementwise floating-point power `a^n`.
    fn powf(a: &Self::Storage, al: &Layout, n: T) -> Self::Storage;

    /// Elementwise floor: largest integer `<= a`.
    fn floor(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise ceil: smallest integer `>= a`.
    fn ceil(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise round-to-nearest, ties away from zero.
    fn round(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic tangent.
    fn tanh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic sine.
    fn sinh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic cosine.
    fn cosh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise sine, in radians.
    fn sin(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise cosine, in radians.
    fn cos(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise tangent, in radians.
    fn tan(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise base-2 logarithm.
    fn log2(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise base-10 logarithm.
    fn log10(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `2^a`.
    fn exp2(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise reciprocal `1 / a`.
    fn recip(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `ln(1 + a)`, accurate for small `a`.
    fn ln_1p(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `e^a - 1`, accurate for small `a`.
    fn exp_m1(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Reduce by taking the arithmetic mean along `axes`.
    ///
    /// The mean is float-only because it entails division in the element type;
    /// integer tensors should cast before taking a mean.
    fn mean(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;
}

/// Activation functions, elementwise unless noted.
///
/// Grouped apart from [`FloatOps`] so the frequently-extended set of
/// activation functions can grow without bloating the math trait, and so
/// backends that specialize activations (for example fused kernels) can
/// implement them independently.
pub trait ActivationOps<T: Float>: Backend<T> {
    /// The logistic function `1 / (1 + e^-a)`, bounded to `(0, 1)`.
    fn sigmoid(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Rectified linear unit `max(0, a)`.
    fn relu(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Sigmoid-weighted linear unit `a * sigmoid(a)`.
    fn silu(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Leaky ReLU: `a` if positive, otherwise `alpha * a`.
    fn leaky_relu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage;

    /// Exponential linear unit: `a` if positive, otherwise `alpha * (e^a - 1)`.
    fn elu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage;

    /// Gaussian error linear unit `a * Phi(a)`.
    ///
    /// Phi is the standard normal CDF. Implementations are backend-specific to
    /// trade accuracy against speed (for example the tanh approximation).
    fn gelu(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Softmax along `axes`: exponentiate and normalize so reduced axes sum to
    /// `1`.
    ///
    /// Backends should subtract the running maximum before exponentiating for
    /// numerical stability. The result keeps the reduced axes (the shape is
    /// unchanged; only the values along `axes` are normalized).
    fn softmax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Log-softmax along `axes`: `log(softmax(a))`, computed stably.
    fn log_softmax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;
}

/// Elementwise equality comparisons, producing a boolean tensor.
pub trait EqOps<T: Element>: Backend<T> + Backend<bool> {
    /// Elementwise `a == b`, returning a boolean storage.
    fn eq(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise `a != b`.
    fn ne(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Elementwise ordering comparisons, producing a boolean tensor.
pub trait OrdOps<T: Numeric>: EqOps<T> {
    /// Elementwise `a < b`.
    fn lt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise `a <= b`.
    fn le(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise `a > b`.
    fn gt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise `a >= b`.
    fn ge(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Floating-point classification predicates, producing a boolean tensor.
pub trait FloatPredicateOps<T: Float>: Backend<T> + Backend<bool> {
    /// Elementwise `a.is_nan()`.
    fn is_nan(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<bool>>::Storage;

    /// Elementwise `a.is_finite()`.
    fn is_finite(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Elementwise selection: pick `a` where `cond` is true, otherwise `b`.
pub trait SelectOps<T: Element>: Backend<T> + Backend<bool> {
    /// `select(cond, a, b)`: an element of the result is the corresponding
    /// element of `a` when the condition holds, and of `b` otherwise.
    ///
    /// All three operands are broadcast to a common shape by the tensor layer
    /// before this is called.
    fn select(
        cond: &<Self as Backend<bool>>::Storage,
        cond_l: &Layout,
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<T>>::Storage;
}

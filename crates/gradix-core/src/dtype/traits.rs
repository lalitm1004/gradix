//! Compile-time trait hierarchy for tensor element types.
//!
//! The hierarchy mirrors the runtime [`DType`] tags with layered trait
//! bounds, so generic code can require exactly the operations it needs:
//!
//! ```text
//! Element                    any storable type
//! ├── Boolean                bool
//! └── Numeric                arithmetic (+ - * / %)
//!     ├── Integer             bit ops, MIN/MAX/BITS
//!     │   ├── SignedInteger    = Integer + Signed   (i8..i64)
//!     │   └── UnsignedInteger  = Integer only        (u8..u64)
//!     └── Signed              cross-cutting: Neg, abs, signum
//!         └── Float            = Signed + transcendentals (f32, f64)
//! ```
//!
//! `Signed` sits beside `Integer` rather than under it, since both signed
//! integers and floats implement it while unsigned integers don't, and
//! floats aren't integers at all.

use std::fmt::Debug;
use std::ops::{
    Add, AddAssign, BitAnd, BitOr, BitXor, Div, DivAssign, Mul, MulAssign, Neg, Not, Rem,
    RemAssign, Shl, Shr, Sub, SubAssign,
};

use crate::dtype::DType;

/// Base storage tier: any type that can be stored as a tensor's element.
///
/// Requires only what's needed to hold a value and bridge it to a runtime
/// [`DType`]. Arithmetic bounds live on [`Numeric`] and below.
pub trait Element: Debug + Copy + PartialEq + Send + Sync + 'static {
    /// The runtime [`DType`] variant corresponding to this type.
    const DTYPE: DType;
    /// The size in bytes of a single element, derived from [`DType::size_of`].
    const SIZE: usize = Self::DTYPE.size_of();
}

/// Boolean tier: logical operations, no arithmetic.
pub trait Boolean: Element {
    /// The boolean "true" value.
    const TRUE: Self;
    /// The boolean "false" value.
    const FALSE: Self;

    fn and(self, rhs: Self) -> Self;
    fn or(self, rhs: Self) -> Self;
    fn xor(self, rhs: Self) -> Self;
    fn not(self) -> Self;
}

/// Arithmetic tier: the core numeric operations shared by every integer and
/// float type (`+ - * / %` and their assigning forms).
pub trait Numeric:
    Element
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + RemAssign
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;

    /// The smaller of `self` and `rhs`.
    ///
    /// For floats this is IEEE `minNum` (ignores `NaN`); for integers it is
    /// the total order.
    fn min(self, rhs: Self) -> Self;
    /// The larger of `self` and `rhs`. See [`Numeric::min`] for `NaN`
    /// semantics.
    fn max(self, rhs: Self) -> Self;
    /// Clamps `self` to `[lo, hi]`. Panics if `lo > hi` (and, for floats, if
    /// either bound is `NaN`), matching `std`.
    fn clamp(self, lo: Self, hi: Self) -> Self;

    /// Whether `self` equals [`Numeric::ZERO`].
    fn is_zero(self) -> bool;

    /// Converts a host `usize` count into `Self`.
    ///
    /// Used to turn element counts into element values (for example the divisor
    /// of a mean). For floats this is exact for counts up to 2^24 (`f32`) or
    /// 2^53 (`f64`); for integers it truncates like `as`.
    fn from_usize(n: usize) -> Self;
}

/// Signed tier: numeric types that have a negation and a notion of sign.
///
/// Implemented by both signed integers and floats, but not unsigned integers,
/// which is why it sits beside [`Integer`] rather than beneath it.
pub trait Signed: Numeric + Neg<Output = Self> {
    /// The absolute value of `self`.
    fn abs(self) -> Self;
    /// The sign of `self`: `-1`, `0`, or `1`.
    fn signum(self) -> Self;

    /// Whether `self` is strictly greater than zero.
    fn is_positive(self) -> bool;
    /// Whether `self` is strictly less than zero.
    fn is_negative(self) -> bool;
}

/// Integer tier: numeric types with bitwise operations and total order.
///
/// Adds the bitwise operators (`& | ^ ! << >>`) and integer-specific
/// constants and checks on top of [`Numeric`]. Both signed and unsigned
/// integers implement it; [`SignedInteger`] and [`UnsignedInteger`] split the
/// two.
pub trait Integer:
    Numeric
    + Ord
    + Eq
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
{
    /// The smallest value this type can represent.
    const MIN: Self;
    /// The largest value this type can represent.
    const MAX: Self;
    /// The number of bits used to represent this type.
    const BITS: u32;

    /// The number of leading zero bits in the binary representation of `self`.
    fn leading_zeros(self) -> u32;
    /// The number of trailing zero bits in the binary representation of `self`.
    fn trailing_zeros(self) -> u32;
    /// The number of set bits in the binary representation of `self`.
    fn count_ones(self) -> u32;
    /// Raises `self` to the power `exp`, computed in the type's own domain.
    fn pow(self, exp: u32) -> Self;
    /// Checked addition: returns `None` on overflow.
    fn checked_add(self, rhs: Self) -> Option<Self>;
    /// Checked subtraction: returns `None` on overflow.
    fn checked_sub(self, rhs: Self) -> Option<Self>;
    /// Checked multiplication: returns `None` on overflow.
    fn checked_mul(self, rhs: Self) -> Option<Self>;
    /// Checked division: returns `None` on overflow or division by zero.
    fn checked_div(self, rhs: Self) -> Option<Self>;
    /// Checked remainder: returns `None` on overflow or division by zero.
    fn checked_rem(self, rhs: Self) -> Option<Self>;
}

/// Marker for integer types that are also [`Signed`] (the `i8`..`i64` family).
pub trait SignedInteger: Integer + Signed {}

/// Marker for integer types that are not [`Signed`] (the `u8`..`u64` family).
pub trait UnsignedInteger: Integer {}

/// Float tier: signed types with transcendental and classification operations.
///
/// Adds the full set of math functions and special values (`NaN`, infinities)
/// on top of [`Signed`]. Implemented by `f32` and `f64`.
pub trait Float: Signed {
    /// The machine epsilon: the difference between `1.0` and the next
    /// representable floating-point value.
    const EPSILON: Self;
    /// The smallest positive normal value this type can represent.
    const MIN: Self;
    /// The largest finite value this type can represent.
    const MAX: Self;

    /// Positive infinity.
    const INFINITY: Self;
    /// Negative infinity.
    const NEG_INFINITY: Self;
    /// Not-a-number.
    const NAN: Self;

    /// The square root of `self`.
    fn sqrt(self) -> Self;
    /// The reciprocal square root of `self`, i.e. `1 / sqrt(self)`.
    fn rsqrt(self) -> Self;
    /// `e` raised to the power `self`.
    fn exp(self) -> Self;
    /// The natural logarithm of `self`.
    fn ln(self) -> Self;
    /// Raises `self` to the integer power `n`.
    fn powi(self, n: i32) -> Self;
    /// Raises `self` to the floating-point power `n`.
    fn powf(self, n: Self) -> Self;
    /// The largest integer less than or equal to `self`.
    fn floor(self) -> Self;
    /// The smallest integer greater than or equal to `self`.
    fn ceil(self) -> Self;
    /// `self` rounded to the nearest integer, with ties away from zero.
    fn round(self) -> Self;
    /// The hyperbolic tangent of `self`.
    fn tanh(self) -> Self;
    /// The hyperbolic sine of `self`.
    fn sinh(self) -> Self;
    /// The hyperbolic cosine of `self`.
    fn cosh(self) -> Self;
    /// The sine of `self`, in radians.
    fn sin(self) -> Self;
    /// The cosine of `self`, in radians.
    fn cos(self) -> Self;
    /// The tangent of `self`, in radians.
    fn tan(self) -> Self;
    /// The base-2 logarithm of `self`.
    fn log2(self) -> Self;
    /// The base-10 logarithm of `self`.
    fn log10(self) -> Self;
    /// `2` raised to the power `self`.
    fn exp2(self) -> Self;
    /// The reciprocal of `self`, i.e. `1 / self`.
    fn recip(self) -> Self;
    /// `ln(1 + self)`, computed accurately even for small `self`.
    fn ln_1p(self) -> Self;
    /// `exp(self) - 1`, computed accurately even for small `self`.
    fn exp_m1(self) -> Self;
    /// The logistic function: `1 / (1 + exp(-self))`.
    fn sigmoid(self) -> Self;

    /// Whether `self` is finite (neither infinite nor `NaN`).
    fn is_finite(self) -> bool;
    /// Whether `self` is `NaN`.
    fn is_nan(self) -> bool;

    /// Converts an `f64` into `Self`, narrowing as needed.
    fn from_f64(n: f64) -> Self;
}

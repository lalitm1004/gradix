//! Blanket [`Element`] and trait-hierarchy impls for the built-in scalar types.
//!
//! Every primitive maps onto a single [`DType`] variant, then implements the
//! widest tier it qualifies for: `bool` stops at [`Boolean`], the fixed-width
//! integers reach [`Integer`] (plus [`SignedInteger`] or [`UnsignedInteger`]),
//! and the floats extend through [`Float`]. The `macro_rules!` bodies below
//! exist only to avoid repeating boilerplate per type; each delegation simply
//! forwards to the corresponding inherent method on the primitive.

use crate::dtype::DType;
use crate::dtype::traits::{
    Boolean, Element, Float, Integer, Numeric, Signed, SignedInteger, UnsignedInteger,
};

macro_rules! impl_element {
    ($($ty:ty => $dtype:ident),* $(,)?) => {
        $(
            impl Element for $ty {
                const DTYPE: DType = DType::$dtype;
            }
        )*
    };
}

impl_element! {
    bool => BOOL,

    u8 => U8,
    u16 => U16,
    u32 => U32,
    u64 => U64,

    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,

    f32 => F32,
    f64 => F64,
}

macro_rules! impl_boolean {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Boolean for $ty {
                const TRUE: Self = true;
                const FALSE: Self = false;

                fn and(self, rhs: Self) -> Self {
                    self && rhs
                }

                fn or(self, rhs: Self) -> Self {
                    self || rhs
                }

                fn xor(self, rhs: Self) -> Self {
                    self ^ rhs
                }

                fn not(self) -> Self {
                    !self
                }
            }
        )*
    };
}

impl_boolean! { bool }

macro_rules! impl_numeric_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Numeric for $ty {
                const ZERO: Self = 0 as Self;
                const ONE: Self = 1 as Self;

                fn is_zero(self) -> bool {
                    self == Self::ZERO
                }

                fn from_usize(n: usize) -> Self {
                    n as Self
                }

                fn min(self, rhs: Self) -> Self {
                    std::cmp::Ord::min(self, rhs)
                }

                fn max(self, rhs: Self) -> Self {
                    std::cmp::Ord::max(self, rhs)
                }

                fn clamp(self, lo: Self, hi: Self) -> Self {
                    std::cmp::Ord::clamp(self, lo, hi)
                }
            }
        )*
    };
}

macro_rules! impl_numeric_float {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Numeric for $ty {
                const ZERO: Self = 0 as Self;
                const ONE: Self = 1 as Self;

                fn is_zero(self) -> bool {
                    self == Self::ZERO
                }

                fn from_usize(n: usize) -> Self {
                    n as Self
                }

                fn min(self, rhs: Self) -> Self {
                    self.min(rhs)
                }

                fn max(self, rhs: Self) -> Self {
                    self.max(rhs)
                }

                fn clamp(self, lo: Self, hi: Self) -> Self {
                    self.clamp(lo, hi)
                }
            }
        )*
    };
}

impl_numeric_integer! {
    u8, u16, u32, u64,
    i8, i16, i32, i64,
}

impl_numeric_float! {
   f32, f64
}

macro_rules! impl_signed {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Signed for $ty {
                fn abs(self) -> Self {
                    self.abs()
                }

                fn signum(self) -> Self {
                    self.signum()
                }

                fn is_positive(self) -> bool {
                    self > Self::ZERO
                }

                fn is_negative(self) -> bool {
                    self < Self::ZERO
                }
            }
        )*
    };
}

impl_signed! {
    i8, i16, i32, i64,
    f32, f64
}

macro_rules! impl_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Integer for $ty {
                const MIN: Self = <$ty>::MIN;
                const MAX: Self = <$ty>::MAX;
                const BITS: u32 = <$ty>::BITS;

                fn leading_zeros(self) -> u32 {
                    self.leading_zeros()
                }

                fn trailing_zeros(self) -> u32 {
                    self.trailing_zeros()
                }

                fn count_ones(self) -> u32 {
                    self.count_ones()
                }

                fn pow(self, exp: u32) -> Self {
                    self.pow(exp)
                }

                fn checked_add(self, rhs: Self) -> Option<Self> {
                    self.checked_add(rhs)
                }

                fn checked_sub(self, rhs: Self) -> Option<Self> {
                    self.checked_sub(rhs)
                }

                fn checked_mul(self, rhs: Self) -> Option<Self> {
                    self.checked_mul(rhs)
                }

                fn checked_div(self, rhs: Self) -> Option<Self> {
                    self.checked_div(rhs)
                }

                fn checked_rem(self, rhs: Self) -> Option<Self> {
                    self.checked_rem(rhs)
                }
            }
        )*
    };
}

impl_integer! {
    u8, u16, u32, u64,
    i8, i16, i32, i64,
}

macro_rules! impl_unsigned_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl UnsignedInteger for $ty {}
        )*
    };
}

macro_rules! impl_signed_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SignedInteger for $ty {}
        )*
    };
}

impl_unsigned_integer! {
    u8, u16, u32, u64,
}

impl_signed_integer! {
    i8, i16, i32, i64,
}

macro_rules! impl_float {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Float for $ty {
                const EPSILON: Self = <$ty>::EPSILON;
                const MIN: Self = <$ty>::MIN;
                const MAX: Self = <$ty>::MAX;

                const INFINITY: Self = <$ty>::INFINITY;
                const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
                const NAN: Self = <$ty>::NAN;

                fn sqrt(self) -> Self {
                    self.sqrt()
                }

                fn rsqrt(self) -> Self {
                    Self::ONE / self.sqrt()
                }

                fn exp(self) -> Self {
                    self.exp()
                }

                fn ln(self) -> Self{
                    self.ln()
                }

                fn powi(self, n: i32) -> Self {
                    self.powi(n)
                }

                fn floor(self) -> Self {
                    self.floor()
                }

                fn ceil(self) -> Self {
                    self.ceil()
                }

                fn round(self) -> Self {
                    self.round()
                }

                fn tanh(self) -> Self {
                    self.tanh()
                }

                fn sinh(self) -> Self {
                    self.sinh()
                }

                fn cosh(self) -> Self {
                    self.cosh()
                }

                fn sin(self) -> Self {
                    self.sin()
                }

                fn cos(self) -> Self {
                    self.cos()
                }

                fn tan(self) -> Self {
                    self.tan()
                }

                fn log2(self) -> Self {
                    self.log2()
                }

                fn log10(self) -> Self {
                    self.log10()
                }

                fn exp2(self) -> Self {
                    self.exp2()
                }

                fn recip(self) -> Self {
                    self.recip()
                }

                fn ln_1p(self) -> Self {
                    self.ln_1p()
                }

                fn exp_m1(self) -> Self {
                    self.exp_m1()
                }

                fn powf(self, n: Self) -> Self {
                    self.powf(n)
                }

                fn sigmoid(self) -> Self {
                    Self::ONE / (Self::ONE + (-self).exp())
                }

                fn is_finite(self) -> bool {
                    self.is_finite()
                }

                fn is_nan(self) -> bool {
                    self.is_nan()
                }

                fn from_f64(n: f64) -> Self {
                    n as $ty
                }
            }
        )*
    };
}

impl_float! {
    f32, f64
}

//! Integration tests for the public `dtype` surface: the `DType` value, the
//! `Element` trait hierarchy, and the blanket impls for the primitive types.
//!
//! Strategies in play:
//! - table-driven cross-consistency (`Element::DTYPE` <-> `DType` <-> `name`/`size`)
//! - compile-time trait-bound coherence via `static_assertions`
//! - property-based tests via `proptest` (predicates, checked ops, float math)
//! - targeted edge-case and `#[should_panic]` tests
//! - `approx`-based floating-point identity checks
//!
//! Note on syntax: the [`Numeric`]/[`Signed`]/[`Integer`]/[`Float`] trait
//! methods shadow the primitives' inherent methods of the same name (`min`,
//! `max`, `clamp`, `abs`, `signum`, `pow`, ...), so both sides of every
//! comparison use fully-qualified trait syntax to avoid ambiguity.

use approx::assert_abs_diff_eq;
use half::{bf16, f16};
use proptest::prelude::*;
use static_assertions::{assert_impl_all, assert_not_impl_any};

use gradix_core::dtype::DType;
use gradix_core::dtype::traits::{
    Boolean, Element, Float, Integer, Numeric, Signed, SignedInteger, UnsignedInteger,
};

// ---------------------------------------------------------------------------
// Compile-time trait hierarchy coherence
// ---------------------------------------------------------------------------

mod hierarchy {
    use super::*;

    assert_impl_all!(bool: Boolean);
    assert_not_impl_any!(bool: Numeric, Integer, Signed, Float);

    assert_impl_all!(u8: Integer, UnsignedInteger);
    assert_impl_all!(u16: Integer, UnsignedInteger);
    assert_impl_all!(u32: Integer, UnsignedInteger);
    assert_impl_all!(u64: Integer, UnsignedInteger);
    assert_not_impl_any!(u8: Signed, SignedInteger, Float);

    assert_impl_all!(i8: Integer, SignedInteger, Signed);
    assert_impl_all!(i16: Integer, SignedInteger, Signed);
    assert_impl_all!(i32: Integer, SignedInteger, Signed);
    assert_impl_all!(i64: Integer, SignedInteger, Signed);
    assert_not_impl_any!(i8: UnsignedInteger);

    assert_impl_all!(f16: Float, Signed);
    assert_impl_all!(bf16: Float, Signed);
    assert_impl_all!(f32: Float, Signed);
    assert_impl_all!(f64: Float, Signed);
    assert_not_impl_any!(f16: Integer, SignedInteger, UnsignedInteger);
    assert_not_impl_any!(bf16: Integer, SignedInteger, UnsignedInteger);
    assert_not_impl_any!(f32: Integer, SignedInteger, UnsignedInteger);
    assert_not_impl_any!(f64: Integer, SignedInteger, UnsignedInteger);

    // Every scalar is also an Element (implied by the tier bounds above, but
    // asserted explicitly for the full primitive set).
    assert_impl_all!(bool: Element);
    assert_impl_all!(u8: Element);
    assert_impl_all!(u16: Element);
    assert_impl_all!(u32: Element);
    assert_impl_all!(u64: Element);
    assert_impl_all!(i8: Element);
    assert_impl_all!(i16: Element);
    assert_impl_all!(i32: Element);
    assert_impl_all!(i64: Element);
    assert_impl_all!(f16: Element);
    assert_impl_all!(bf16: Element);
    assert_impl_all!(f32: Element);
    assert_impl_all!(f64: Element);

    // Markers sit on top of Integer.
    assert_impl_all!(i64: Integer, SignedInteger);
    assert_impl_all!(u64: Integer, UnsignedInteger);
}

// ---------------------------------------------------------------------------
// Element::DTYPE <-> DType lockstep, with metadata consistency
// ---------------------------------------------------------------------------

macro_rules! element_lockstep {
    ($($ty:ty => $dtype:ident => $sz:expr => $bits:expr),* $(,)?) => {$(
        paste::paste! {
            #[test]
            fn [<lockstep_ $dtype:lower>]() {
                assert_eq!(<$ty as Element>::DTYPE, DType::$dtype);
                assert_eq!(<$ty as Element>::SIZE, $sz);
                assert_eq!(<$ty as Element>::SIZE, std::mem::size_of::<$ty>());
                assert_eq!(DType::$dtype.size_of(), $sz);
                assert_eq!(DType::$dtype.bits(), $bits);
            }
        }
    )*};
}

element_lockstep! {
    bool => BOOL => 1 => 8,
    u8   => U8   => 1 => 8,
    u16  => U16  => 2 => 16,
    u32  => U32  => 4 => 32,
    u64  => U64  => 8 => 64,
    i8   => I8   => 1 => 8,
    i16  => I16  => 2 => 16,
    i32  => I32  => 4 => 32,
    i64  => I64  => 8 => 64,
    bf16 => BF16 => 2 => 16,
    f16  => F16  => 2 => 16,
    f32  => F32  => 4 => 32,
    f64  => F64  => 8 => 64,
}

#[test]
fn dtype_names_match_primitives() {
    for (dtype, name) in [
        (DType::BOOL, "bool"),
        (DType::U8, "u8"),
        (DType::U16, "u16"),
        (DType::U32, "u32"),
        (DType::U64, "u64"),
        (DType::I8, "i8"),
        (DType::I16, "i16"),
        (DType::I32, "i32"),
        (DType::I64, "i64"),
        (DType::BF16, "bf16"),
        (DType::F16, "f16"),
        (DType::F32, "f32"),
        (DType::F64, "f64"),
    ] {
        assert_eq!(dtype.name(), name);
        assert_eq!(dtype.to_string(), name);
    }
}

// ---------------------------------------------------------------------------
// Tier constants agree with std
// ---------------------------------------------------------------------------

#[test]
fn integer_constants_match_std() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Integer>::MIN, <$ty>::MIN);
            assert_eq!(<$ty as Integer>::MAX, <$ty>::MAX);
            assert_eq!(<$ty as Integer>::BITS, <$ty>::BITS);
        )*};
    }
    check!(u8, u16, u32, u64, i8, i16, i32, i64);
}

#[test]
fn float_constants_match_std() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Float>::EPSILON, <$ty>::EPSILON);
            assert_eq!(<$ty as Float>::MIN, <$ty>::MIN);
            assert_eq!(<$ty as Float>::MAX, <$ty>::MAX);
            assert_eq!(<$ty as Float>::INFINITY, <$ty>::INFINITY);
            assert_eq!(<$ty as Float>::NEG_INFINITY, <$ty>::NEG_INFINITY);
            assert!(<$ty as Float>::NAN.is_nan());
        )*};
    }
    check!(f16, bf16, f32, f64);
}

#[test]
fn numeric_identity_constants_match_std() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Numeric>::ZERO, 0 as $ty);
            assert_eq!(<$ty as Numeric>::ONE, 1 as $ty);
        )*};
    }
    check!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64);
}

#[test]
fn half_numeric_identity_constants() {
    // The half types have no `as` cast from integers, so their ZERO/ONE are
    // the `half` crate's associated constants rather than `0 as Self`.
    assert_eq!(<f16 as Numeric>::ZERO, f16::ZERO);
    assert_eq!(<f16 as Numeric>::ONE, f16::ONE);
    assert_eq!(<bf16 as Numeric>::ZERO, bf16::ZERO);
    assert_eq!(<bf16 as Numeric>::ONE, bf16::ONE);
}

// ---------------------------------------------------------------------------
// Numeric behavior: min / max / clamp / from_usize / is_zero
// ---------------------------------------------------------------------------

#[test]
fn integer_numeric_basics() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Numeric>::min(3, 5), 3);
            assert_eq!(<$ty as Numeric>::max(3, 5), 5);
            assert_eq!(<$ty as Numeric>::clamp(10, 0, 5), 5);
            assert_eq!(<$ty as Numeric>::clamp(2, 0, 5), 2);
            assert!(<$ty as Numeric>::is_zero(0));
            assert!(!<$ty as Numeric>::is_zero(1));
            assert_eq!(<$ty as Numeric>::from_usize(42), 42 as $ty);
        )*};
    }
    check!(u8, u16, u32, u64, i8, i16, i32, i64);
}

#[test]
fn integer_clamp_bounds() {
    assert_eq!(<i32 as Numeric>::clamp(-1, 0, 5), 0);
    assert_eq!(<i32 as Numeric>::clamp(2, 0, 5), 2);
    assert_eq!(<i32 as Numeric>::clamp(7, 0, 5), 5);
}

#[test]
fn float_numeric_basics() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Numeric>::min(3.0, 5.0), 3.0);
            assert_eq!(<$ty as Numeric>::max(3.0, 5.0), 5.0);
            // IEEE minNum/maxNum ignore NaN.
            assert_eq!(<$ty as Numeric>::min(<$ty as Float>::NAN, 5.0), 5.0);
            assert_eq!(<$ty as Numeric>::max(<$ty as Float>::NAN, 5.0), 5.0);
            assert_eq!(<$ty as Numeric>::clamp(10.0, 0.0, 5.0), 5.0);
            assert!(<$ty as Numeric>::is_zero(0.0));
            assert!(!<$ty as Numeric>::is_zero(1.0));
            assert_eq!(<$ty as Numeric>::from_usize(42), 42.0);
        )*};
    }
    check!(f32, f64);
}

#[test]
fn half_numeric_basics() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Numeric>::min(<$ty>::from_f64(3.0), <$ty>::from_f64(5.0)), <$ty>::from_f64(3.0));
            assert_eq!(<$ty as Numeric>::max(<$ty>::from_f64(3.0), <$ty>::from_f64(5.0)), <$ty>::from_f64(5.0));
            // IEEE minNum/maxNum ignore NaN.
            assert_eq!(<$ty as Numeric>::min(<$ty as Float>::NAN, <$ty>::from_f64(5.0)), <$ty>::from_f64(5.0));
            assert_eq!(<$ty as Numeric>::max(<$ty as Float>::NAN, <$ty>::from_f64(5.0)), <$ty>::from_f64(5.0));
            assert_eq!(<$ty as Numeric>::clamp(<$ty>::from_f64(10.0), <$ty>::from_f64(0.0), <$ty>::from_f64(5.0)), <$ty>::from_f64(5.0));
            assert!(<$ty as Numeric>::is_zero(<$ty>::from_f64(0.0)));
            assert!(!<$ty as Numeric>::is_zero(<$ty>::from_f64(1.0)));
            assert_eq!(<$ty as Numeric>::from_usize(42), <$ty>::from_f64(42.0));
        )*};
    }
    check!(f16, bf16);
}

#[test]
#[should_panic]
fn integer_clamp_panics_when_lo_gt_hi() {
    let _ = <i32 as Numeric>::clamp(5, 10, 5);
}

#[test]
#[should_panic]
fn float_clamp_panics_on_nan_bound() {
    let _ = <f64 as Numeric>::clamp(1.0, f64::NAN, 5.0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn integer_clamp_matches_std(lower in i32::MIN..i32::MAX, width in i32::MIN..i32::MAX) {
        let (lo, hi) = if lower <= width {
            (lower, width)
        } else {
            (width, lower)
        };
        // Midpoint in [lo, hi], computed without overflow via i64.
        let a = ((lo as i64 + hi as i64) / 2) as i32;
        prop_assert!(lo <= a && a <= hi);
        prop_assert_eq!(<i32 as Numeric>::clamp(a, lo, hi), *Ord::clamp(&a, &lo, &hi));
    }

    #[test]
    fn integer_min_max_match_std(a: i64, b: i64) {
        prop_assert_eq!(<i64 as Numeric>::min(a, b), Ord::min(a, b));
        prop_assert_eq!(<i64 as Numeric>::max(a, b), Ord::max(a, b));
    }

    #[test]
    fn from_usize_is_cast_for_u32(u in 0usize..u32::MAX as usize) {
        prop_assert_eq!(<u32 as Numeric>::from_usize(u), u as u32);
    }

    #[test]
    fn from_usize_exact_within_f32_mantissa(u in 0usize..(1 << 24)) {
        prop_assert_eq!(<f32 as Numeric>::from_usize(u), u as f32);
    }

    #[test]
    fn from_usize_exact_within_f64_mantissa(u in 0usize..(1 << 53)) {
        prop_assert_eq!(<f64 as Numeric>::from_usize(u), u as f64);
    }
}

// ---------------------------------------------------------------------------
// Signed behavior
// ---------------------------------------------------------------------------

#[test]
fn signed_abs_signum_basic() {
    assert_eq!(<i32 as Signed>::abs(-3), 3);
    assert_eq!(<i32 as Signed>::abs(3), 3);
    assert_eq!(<i32 as Signed>::signum(-3), -1);
    assert_eq!(<i32 as Signed>::signum(0), 0);
    assert_eq!(<i32 as Signed>::signum(3), 1);

    assert!(<i32 as Signed>::is_positive(1));
    assert!(!<i32 as Signed>::is_positive(0));
    assert!(<i32 as Signed>::is_negative(-1));
    assert!(!<i32 as Signed>::is_negative(0));
}

#[test]
fn half_signed_abs_signum_basic() {
    // The half `abs` clears the sign bit directly rather than delegating to an
    // inherent method, so exercise it alongside signum and positivity.
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert_eq!(<$ty as Signed>::abs(<$ty>::from_f64(-3.0)), <$ty>::from_f64(3.0));
            assert_eq!(<$ty as Signed>::abs(<$ty>::from_f64(3.0)), <$ty>::from_f64(3.0));
            assert_eq!(<$ty as Signed>::signum(<$ty>::from_f64(-3.0)), <$ty>::from_f64(-1.0));
            assert_eq!(<$ty as Signed>::signum(<$ty>::from_f64(3.0)), <$ty>::from_f64(1.0));

            assert!(<$ty as Signed>::is_positive(<$ty>::from_f64(1.0)));
            assert!(!<$ty as Signed>::is_positive(<$ty>::from_f64(0.0)));
            assert!(<$ty as Signed>::is_negative(<$ty>::from_f64(-1.0)));
            assert!(!<$ty as Signed>::is_negative(<$ty>::from_f64(0.0)));
        )*};
    }
    check!(f16, bf16);
}

#[test]
#[should_panic]
fn signed_abs_panics_at_i8_min() {
    // Rust's inherent `i8::MIN.abs()` overflows, which panics in debug builds
    // (and is UB to rely on). The trait's `abs` delegates to it verbatim, so
    // it must exhibit the same panic rather than silently wrap.
    let _ = <i8 as Signed>::abs(i8::MIN);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn signed_positivity_consistency(a: i32) {
        prop_assert_eq!(<i32 as Signed>::is_positive(a), a > 0);
        prop_assert_eq!(<i32 as Signed>::is_negative(a), a < 0);
    }

    #[test]
    fn signed_abs_matches_std(a: i32) {
        prop_assert_eq!(<i32 as Signed>::abs(a), a.wrapping_abs());
    }
}

// ---------------------------------------------------------------------------
// Integer behavior: checked ops, pow, bit helpers
// ---------------------------------------------------------------------------

#[test]
fn integer_checked_add_overflow() {
    assert_eq!(<u8 as Integer>::checked_add(u8::MAX, 1), None);
    assert_eq!(<u8 as Integer>::checked_add(u8::MAX, 0), Some(u8::MAX));
}

#[test]
fn integer_checked_sub_underflow() {
    assert_eq!(<u8 as Integer>::checked_sub(0, 1), None);
    assert_eq!(<u8 as Integer>::checked_sub(5, 3), Some(2));
}

#[test]
fn integer_checked_mul_overflow() {
    assert_eq!(<u8 as Integer>::checked_mul(u8::MAX, 2), None);
    assert_eq!(<u8 as Integer>::checked_mul(3, 4), Some(12));
}

#[test]
fn integer_checked_div() {
    assert_eq!(<i32 as Integer>::checked_div(7, 2), Some(3));
    assert_eq!(<i32 as Integer>::checked_div(7, 0), None);
    // Signed overflow: MIN / -1.
    assert_eq!(<i32 as Integer>::checked_div(i32::MIN, -1), None);
}

#[test]
fn integer_checked_rem() {
    assert_eq!(<i32 as Integer>::checked_rem(7, 2), Some(1));
    assert_eq!(<i32 as Integer>::checked_rem(7, 0), None);
    assert_eq!(<i32 as Integer>::checked_rem(i32::MIN, -1), None);
}

#[test]
fn integer_pow_and_bit_helpers() {
    assert_eq!(<u32 as Integer>::pow(2, 10), 1024);
    assert_eq!(<u32 as Integer>::pow(0, 0), 1);
    assert_eq!(<u8 as Integer>::leading_zeros(0b0001_0000), 3);
    assert_eq!(<u8 as Integer>::trailing_zeros(0b0001_0000), 4);
    assert_eq!(<u8 as Integer>::count_ones(0b1011_0000), 3);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn checked_mul_matches_std(a: u32, b: u32) {
        prop_assert_eq!(<u32 as Integer>::checked_mul(a, b), a.checked_mul(b));
    }

    #[test]
    fn checked_add_sub_match_std(a: u16, b: u16) {
        prop_assert_eq!(<u16 as Integer>::checked_add(a, b), a.checked_add(b));
        prop_assert_eq!(<u16 as Integer>::checked_sub(a, b), a.checked_sub(b));
    }

    #[test]
    fn pow_matches_std(a in 0u32..16u32, e in 0u32..8u32) {
        prop_assert_eq!(<u32 as Integer>::pow(a, e), a.pow(e));
    }
}

// ---------------------------------------------------------------------------
// Boolean behavior
// ---------------------------------------------------------------------------

#[test]
fn boolean_operations() {
    assert!(<bool as Boolean>::and(true, true));
    assert!(!<bool as Boolean>::and(true, false));
    assert!(<bool as Boolean>::or(false, true));
    assert!(<bool as Boolean>::xor(true, false));
    assert!(!<bool as Boolean>::xor(true, true));
    assert!(!<bool as Boolean>::not(true));
    assert!(<bool as Boolean>::not(false));
}

// ---------------------------------------------------------------------------
// Float behavior: hand-written math identities and special values
// ---------------------------------------------------------------------------

#[test]
fn float_special_values() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert!(<$ty as Float>::NAN.is_nan());
            assert_eq!(<$ty as Float>::INFINITY, <$ty>::INFINITY);
            assert_eq!(<$ty as Float>::NEG_INFINITY, <$ty>::NEG_INFINITY);
            assert!(<$ty as Float>::sqrt(-1.0).is_nan());
            assert!(<$ty as Float>::is_nan(<$ty as Float>::NAN));
            assert!(!<$ty as Float>::is_nan(1.0));
            assert!(<$ty as Float>::is_finite(1.0));
            assert!(!<$ty as Float>::is_finite(<$ty as Float>::INFINITY));
            assert!(!<$ty as Float>::is_finite(<$ty as Float>::NAN));
            assert_eq!(<$ty as Float>::from_f64(1.5), 1.5);
        )*};
    }
    check!(f32, f64);
}

#[test]
fn half_special_values() {
    macro_rules! check {
        ($($ty:ty),*) => {$(
            assert!(<$ty as Float>::NAN.is_nan());
            assert_eq!(<$ty as Float>::INFINITY, <$ty>::INFINITY);
            assert_eq!(<$ty as Float>::NEG_INFINITY, <$ty>::NEG_INFINITY);
            assert!(<$ty as Float>::sqrt(<$ty>::from_f64(-1.0)).is_nan());
            assert!(<$ty as Float>::is_nan(<$ty as Float>::NAN));
            assert!(!<$ty as Float>::is_nan(<$ty>::from_f64(1.0)));
            assert!(<$ty as Float>::is_finite(<$ty>::from_f64(1.0)));
            assert!(!<$ty as Float>::is_finite(<$ty as Float>::INFINITY));
            assert!(!<$ty as Float>::is_finite(<$ty as Float>::NAN));
            assert_eq!(<$ty as Float>::from_f64(1.5), <$ty>::from_f64(1.5));
        )*};
    }
    check!(f16, bf16);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    #[test]
    fn rsqrt_matches_recip_sqrt(x in 0.01f64..1000.0f64) {
        assert_abs_diff_eq!(<f64 as Float>::rsqrt(x), 1.0 / x.sqrt(), epsilon = 1e-6);
    }

    #[test]
    fn recip_matches_one_over(x in 0.01f64..1000.0f64) {
        assert_abs_diff_eq!(<f64 as Float>::recip(x), 1.0 / x, epsilon = 1e-9);
    }

    #[test]
    fn sigmoid_symmetric(x in -30.0f64..30.0f64) {
        let s = <f64 as Float>::sigmoid(x);
        let s_neg = <f64 as Float>::sigmoid(-x);
        assert_abs_diff_eq!(s + s_neg, 1.0, epsilon = 1e-9);
        // Always bounded in (0, 1).
        prop_assert!(s > 0.0 && s < 1.0);
    }

    #[test]
    fn ln_1p_matches_ln(x in -0.5f64..0.5f64) {
        assert_abs_diff_eq!(<f64 as Float>::ln_1p(x), (1.0 + x).ln(), epsilon = 1e-6);
    }

    #[test]
    fn exp_m1_matches_exp(x in -10.0f64..10.0f64) {
        assert_abs_diff_eq!(<f64 as Float>::exp_m1(x), x.exp() - 1.0, epsilon = 1e-9);
    }

    #[test]
    fn log2_exp2_roundtrip(x in 0.01f64..1000.0f64) {
        assert_abs_diff_eq!(<f64 as Float>::exp2(<f64 as Float>::log2(x)), x, epsilon = 1e-6);
    }

    #[test]
    fn powi_matches_multiplication(x in -5.0f64..5.0f64, n in 0i32..10i32) {
        let mut acc = 1.0f64;
        for _ in 0..n {
            acc *= x;
        }
        assert_abs_diff_eq!(<f64 as Float>::powi(x, n), acc, epsilon = 1e-9);
    }

    #[test]
    fn powf_matches_powi_for_integers(x in 0.1f64..10.0f64, n in 0i32..5i32) {
        let nf = n as f64;
        assert_abs_diff_eq!(<f64 as Float>::powf(x, nf), <f64 as Float>::powi(x, n), epsilon = 1e-9);
    }

    #[test]
    fn floor_ceil_relationship(x in -100.0f64..100.0f64) {
        prop_assert!(<f64 as Float>::floor(x) <= x);
        prop_assert!(<f64 as Float>::ceil(x) >= x);
    }
}

#[test]
fn float_trig_and_hyperbolic_spot_checks() {
    assert_abs_diff_eq!(<f64 as Float>::sin(0.0), 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(<f64 as Float>::cos(0.0), 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(<f64 as Float>::tan(0.0), 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(<f64 as Float>::tanh(0.0), 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(<f64 as Float>::sinh(0.0), 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(<f64 as Float>::cosh(0.0), 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(
        <f64 as Float>::exp(1.0),
        std::f64::consts::E,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        <f64 as Float>::ln(std::f64::consts::E),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(<f64 as Float>::log10(1000.0), 3.0, epsilon = 1e-12);
    assert_eq!(<f64 as Float>::round(2.5), 3.0);
    assert_eq!(<f64 as Float>::round(-2.5), -3.0);
}

#[test]
fn half_float_math_matches_f32() {
    // The half transcendentals delegate through `f32`, so they must agree with
    // the `f32` result rounded back to the half format.
    macro_rules! check {
        ($($ty:ty),*) => {$(
            let x = <$ty>::from_f64(2.0);
            assert_eq!(<$ty as Float>::sqrt(x), <$ty>::from_f32(2.0f32.sqrt()));
            assert_eq!(<$ty as Float>::exp(x), <$ty>::from_f32(2.0f32.exp()));
            assert_eq!(<$ty as Float>::ln(x), <$ty>::from_f32(2.0f32.ln()));
            assert_eq!(<$ty as Float>::tanh(x), <$ty>::from_f32(2.0f32.tanh()));
            assert_eq!(<$ty as Float>::sin(x), <$ty>::from_f32(2.0f32.sin()));
            assert_eq!(<$ty as Float>::log2(x), <$ty>::from_f32(2.0f32.log2()));
            assert_eq!(<$ty as Float>::exp2(x), <$ty>::from_f32(2.0f32.exp2()));
            assert_eq!(<$ty as Float>::recip(x), <$ty>::from_f32(2.0f32.recip()));
            assert_eq!(<$ty as Float>::powi(x, 3), <$ty>::from_f32(2.0f32.powi(3)));
            assert_eq!(
                <$ty as Float>::sigmoid(x),
                <$ty>::from_f32(1.0 / (1.0 + (-2.0f32).exp()))
            );
            assert_eq!(
                <$ty as Float>::round(<$ty>::from_f64(2.5)),
                <$ty>::from_f32(2.5f32.round())
            );
        )*};
    }
    check!(f16, bf16);
}

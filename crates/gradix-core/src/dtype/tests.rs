//! In-module unit tests for [`DType`]: the value-level predicates, their
//! mutual coverage of the enum, and the derived `size_of`/`bits` relationships.
//!
//! These focus on the runtime tag itself. Cross-checks against the compile-time
//! `Element` hierarchy live in `crates/gradix-core/tests/dtype.rs`.

use super::DType;

/// Every variant, in canonical declaration order. Used to drive table tests so
/// that adding a variant forces a decision about every predicate and metadata.
const ALL: [DType; 13] = [
    DType::BOOL,
    DType::U8,
    DType::U16,
    DType::U32,
    DType::U64,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::BF16,
    DType::F16,
    DType::F32,
    DType::F64,
];

const ALL_NAMES: [&str; 13] = [
    "bool", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "bf16", "f16", "f32", "f64",
];

const ALL_SIZES: [usize; 13] = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 2, 4, 8];

#[test]
fn enum_is_exhaustive_and_names_line_up() {
    // The number of variants must stay in lockstep with the tables above; a
    // new variant w/o a corresponding entry here is a silent coverage gap.
    assert_eq!(ALL.len(), 13);
    assert_eq!(ALL_NAMES.len(), ALL.len());
    assert_eq!(ALL_SIZES.len(), ALL.len());

    for (dtype, (name, size)) in ALL.iter().zip(ALL_NAMES.iter().zip(ALL_SIZES.iter())) {
        assert_eq!(dtype.name(), *name, "name mismatch for {dtype:?}");
        assert_eq!(dtype.size_of(), *size, "size_of mismatch for {dtype:?}");
    }
}

#[test]
fn bits_is_eight_times_size() {
    for dtype in ALL {
        assert_eq!(
            dtype.bits(),
            dtype.size_of() * 8,
            "bits mismatch for {dtype:?}"
        );
    }
}

/// A single row of [`truth_table`]: the predicate, the expected bitmap, and a
/// human-readable name for diagnostics.
type TruthRow = (fn(&DType) -> bool, u16, &'static str);

/// Table of (predicate, expected bitmap over `ALL`, predicate-name) triples.
///
/// A `1` bit means the predicate is `true` for that variant. This encodes the
/// full truth table in one place and is checked against the live predicates.
///
/// Bit `12 - i` corresponds to `ALL[i]` (MSB = `ALL[0]` = `BOOL`), in
/// declaration order:
///
/// ```text
/// bit 12          11 10 9 8    7 6 5 4    3 2      1 0
///      BOOL        U8..U64     I8..I64    BF16 F16  F32 F64
/// ```
const fn truth_table() -> [TruthRow; 6] {
    [
        (DType::is_bool, 0b1_0000_0000_0000, "is_bool"),
        (DType::is_numeric, 0b0_1111_1111_1111, "is_numeric"),
        (DType::is_integer, 0b0_1111_1111_0000, "is_integer"),
        (DType::is_signed, 0b0_0000_1111_1111, "is_signed"),
        (DType::is_unsigned, 0b0_1111_0000_0000, "is_unsigned"),
        (DType::is_float, 0b0_0000_0000_1111, "is_float"),
    ]
}

#[test]
fn predicate_truth_table_matches() {
    let table = truth_table();
    for (pred, expected, name) in table {
        let got = ALL
            .iter()
            .enumerate()
            .fold(0u16, |acc, (i, d)| acc | ((pred(d) as u16) << (12 - i)));
        assert_eq!(got, expected, "predicate `{name}` truth table mismatch");
    }
}

#[test]
fn predicates_partition_the_variants() {
    // Exactly one of the "kind" predicates (bool/integer/float) is true per
    // variant, and the signed/unsigned split covers all integers exactly once.
    for dtype in ALL {
        let kinds = [
            dtype.is_bool() as u32,
            dtype.is_integer() as u32,
            dtype.is_float() as u32,
        ];
        assert_eq!(
            kinds.iter().sum::<u32>(),
            1,
            "expected exactly one kind for {dtype:?}"
        );

        if dtype.is_integer() {
            assert_ne!(
                dtype.is_signed(),
                dtype.is_unsigned(),
                "integer {dtype:?} must be exactly one of signed/unsigned"
            );
        } else {
            assert!(!dtype.is_unsigned(), "non-integer {dtype:?} is unsigned");
        }
    }
}

#[test]
fn prediate_implications_hold() {
    for dtype in ALL {
        assert_eq!(
            dtype.is_bool(),
            !dtype.is_numeric(),
            "bool == !numeric for {dtype:?}"
        );
        if dtype.is_integer() {
            assert!(dtype.is_numeric(), "integer implies numeric ({dtype:?})");
        }
        if dtype.is_float() {
            assert!(dtype.is_signed(), "float implies signed ({dtype:?})");
            assert!(dtype.is_numeric(), "float implies numeric ({dtype:?})");
            assert!(!dtype.is_integer(), "float is not integer ({dtype:?})");
        }
        if dtype.is_signed() {
            assert!(dtype.is_numeric(), "signed implies numeric ({dtype:?})");
        }
        if dtype.is_unsigned() {
            assert!(!dtype.is_bool(), "unsigned is not bool ({dtype:?})");
            assert!(!dtype.is_signed(), "unsigned is not signed ({dtype:?})");
            assert!(!dtype.is_float(), "unsigned is not float ({dtype:?})");
        }
    }
}

#[test]
fn display_matches_name() {
    for dtype in ALL {
        assert_eq!(
            dtype.to_string(),
            dtype.name(),
            "Display != name for {dtype:?}"
        );
    }
}

//! Runtime reperesentation of an element type.
//!
//! Unlike the compile-time [`Element`](traits::Element) trait hierarchy,
//! [`DType`] is a value that can be stored, compared, printed, and dispatched
//! on at runtime - the analogue of `torch.dtype`. Every [`Element`](traits::Element) impl
//! carries its corresponding `DType` as an associated constant, so the two
//! stay in sync by construction.

mod impls;
pub mod traits;

/// The runtime tag identifying an element type.
///
/// `DType` is a plain value, not a type parameter: it can be stored, compared,
/// and dispatched on at runtime. Each variant maps one-to-one onto an
/// [`Element`](traits::Element) impl, and every concrete element type carries
/// its `DType` as [`Element::DTYPE`](traits::Element::DTYPE), keeping the two
/// representations in lockstep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// A single-byte boolean, corresponding to Rust's `bool`.
    BOOL,

    /// An unsigned 8-bit integer (`u8`).
    U8,
    /// An unsigned 16-bit integer (`u16`).
    U16,
    /// An unsigned 32-bit integer (`u32`).
    U32,
    /// An unsigned 64-bit integer (`u64`).
    U64,

    /// A signed 8-bit integer (`i8`).
    I8,
    /// A signed 16-bit integer (`i16`).
    I16,
    /// A signed 32-bit integer (`i32`).
    I32,
    /// A signed 64-bit integer (`i64`).
    I64,

    /// A 16-bit brain floating-point number (bfloat16).
    BF16,
    /// A 16-bit IEEE 754 half-precision floating-point number.
    F16,
    /// A 32-bit IEEE 754 float (`f32`).
    F32,
    /// A 64-bit IEEE 754 float (`f64`).
    F64,
}

impl DType {
    /// The size in bytes of a single element of this type.
    pub const fn size_of(&self) -> usize {
        match self {
            DType::BOOL | DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 | DType::BF16 | DType::F16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }

    /// The size in bits of a single element of this type, i.e. [`DType::size_of`] times 8.
    pub const fn bits(&self) -> usize {
        self.size_of() * 8
    }

    /// Whether this is the [`BOOL`](DType::BOOL) type.
    pub const fn is_bool(&self) -> bool {
        matches!(self, DType::BOOL)
    }

    /// Whether this type supports arithmetic, i.e. anything except [`BOOL`](DType::BOOL).
    pub const fn is_numeric(&self) -> bool {
        !self.is_bool()
    }

    /// Whether this is an integer type (signed or unsigned).
    pub const fn is_integer(&self) -> bool {
        matches!(
            self,
            DType::U8
                | DType::U16
                | DType::U32
                | DType::U64
                | DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
        )
    }

    /// Whether this type can hold negative values: a signed integer or a float.
    pub const fn is_signed(&self) -> bool {
        matches!(
            self,
            DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
                | DType::BF16
                | DType::F16
                | DType::F32
                | DType::F64
        )
    }

    /// Whether this is an unsigned integer type.
    pub const fn is_unsigned(&self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    /// Whether this is a floating-point type.
    pub const fn is_float(&self) -> bool {
        matches!(self, DType::BF16 | DType::F16 | DType::F32 | DType::F64)
    }

    /// The canonical name of this type, such as `"f32"` or `"bool"`.
    pub const fn name(self) -> &'static str {
        match self {
            DType::BOOL => "bool",

            DType::U8 => "u8",
            DType::U16 => "u16",
            DType::U32 => "u32",
            DType::U64 => "u64",

            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::I64 => "i64",

            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::F32 => "f32",
            DType::F64 => "f64",
        }
    }
}

impl std::fmt::Display for DType {
    /// Formats the type using its [`DType::name`].
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests;

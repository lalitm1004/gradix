use thiserror::Error;

/// Errors that can arise while building or querying a [`Layout`](crate::layout::Layout).
#[derive(Debug, Error)]
pub enum LayoutError {
    /// An arithmetic operation on shapes, strides, or offsets overflowed `usize`.
    #[error("integer overflow while calculating {operation}")]
    Overflow { operation: &'static str },

    /// An index is out of bounds along a specific axis.
    #[error("index {index} out of bounds for axis {axis} of size {size}")]
    IndexOutOfBound {
        axis: usize,
        index: usize,
        size: usize,
    },

    /// The number of indices supplied does not match the layout's rank.
    #[error("index rank {actual} does not match expected rank {expected}")]
    BadIndexRank { expected: usize, actual: usize },

    /// An axis argument is out of bounds for the layout's rank.
    #[error("axis {axis} out of bounds for rank {rank}")]
    BadAxis { axis: usize, rank: usize },

    /// A permutation is malformed: wrong length, out-of-range, or duplicate axes.
    #[error("invalid permutation {perm:?} for rank {rank}")]
    BadPermutation { perm: Vec<usize>, rank: usize },

    /// The number of strides/values does not match the shape's rank.
    #[error("expected {expected} entries but got {actual}")]
    StridesLenMismatch { expected: usize, actual: usize },

    /// A reshape or flatten was requested on a non-contiguous layout, which
    /// would require copying data rather than reinterpreting it.
    #[error("cannot reinterpret a non-contiguous layout; call `as_contiguous` first")]
    NotContiguous,

    /// Two dimensions are incompatible for broadcasting along an axis.
    #[error("cannot broadcast dimension {dim} to {other} on axis {axis}")]
    BroadcastIncompatible {
        axis: usize,
        dim: usize,
        other: usize,
    },

    /// A squeeze was requested on an axis whose dimension is not 1.
    #[error("cannot squeeze axis {axis} of dimension {dim}; only size-1 axes can be squeezed")]
    SqueezeNonSingleton { axis: usize, dim: usize },
}

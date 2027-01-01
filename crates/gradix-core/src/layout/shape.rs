use crate::layout::LayoutError;

/// The shape of a tensor: its dimensions and precomputed element count.
///
/// A [`Shape`] stores the per-axis dimensions (`dims`) together with their
/// product (`size`), so that queries like [`Shape::size`] and [`Shape::rank`]
/// are cheap. [Scalar](Shape::is_scalar) shapes (rank 0) contain exactly one
/// element.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    size: usize,
    dims: Vec<usize>,
}

impl Shape {
    /// Build a [`Shape`] from a list of dimensions.
    ///
    /// Returns [`LayoutError::Overflow`] if the element count (the product of
    /// `dims`, treating zero-size dimensions as contributing zero) exceeds
    /// `usize`.
    pub fn new(dims: impl Into<Vec<usize>>) -> Result<Self, LayoutError> {
        let dims = dims.into();

        // Invariant: the product of dims, counting zeros as ones, fits inside usize::MAX
        dims.iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d.max(1)))
            .ok_or(LayoutError::Overflow {
                operation: "shape size calculation",
            })?;

        // Cannot overflow, given the check above
        let size = dims.iter().product();

        // SAFETY: The invariant was checked and size is the product of dims
        Ok(unsafe { Self::new_unchecked(size, dims) })
    }

    /// Build a [`Shape`] from a precomputed `size` and `dims` without
    /// re-validating the product invariant.
    ///
    /// # Safety
    ///
    /// `size` must equal the product of `dims`, with zero-size dims allowed.
    pub unsafe fn new_unchecked(size: usize, dims: Vec<usize>) -> Self {
        Self { size, dims }
    }

    /// The per-axis dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The total number of elements (the product of [`Shape::dims`]).
    pub fn size(&self) -> usize {
        self.size
    }

    /// The number of dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Whether this is a scalar shape (rank 0).
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Whether this shape has zero elements (some dimension is `0`).
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

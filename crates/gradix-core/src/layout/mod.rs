//! Memory layout for tensors: shape, strides, and offset.
//!
//! A [`Layout`] describes how a logical multi-dimensional array maps onto a
//! flat backing buffer, independent of the element type. It is the analogue of
//! `torch`'s stride/offset metadata: cheap to clone, and reusable across every
//! tensor dtype because all arithmetic is in element units.
//!
//! # Invariants
//!
//! A [`Layout`] upholds the following, which the safe constructors establish
//! and the `unsafe` constructors trust the caller to maintain:
//!
//! - `strides.len() == shape.rank()`.
//! - `shape.size()` is the product of `shape.dims()`, with zero-size dims
//!   contributing zero (see [`Shape::new`]).
//! - For the "checked" linear-offset queries ([`Layout::offset_of`],
//!   [`Layout::offsets`]), every computed offset fits in `usize`; when a shape
//!   is so large that `idx * stride` would overflow, these return
//!   [`LayoutError::Overflow`] rather than wrapping.
//!
//! # Checked vs unchecked
//!
//! The primary API returns [`Result`] and performs bounds/overflow checks so
//! that misuse is reported as [`LayoutError`] instead of silent corruption.
//! Hot paths (kernel inner loops, code that has already validated indices)
//! can use the `*_unchecked` variants, which skip those checks and treat
//! out-of-bounds input as undefined behavior.
mod error;
mod shape;

pub use error::LayoutError;
pub use shape::Shape;

use std::ops::Range;

/// Memory layout of a multi-dimensional array in element units.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
}

impl Layout {
    /// The row-major (C-contiguous) layout for `shape`.
    ///
    /// `offset` is `0` and strides are the standard contiguous ones, with the
    /// last axis having stride `1`.
    ///
    /// # Panics
    ///
    /// Panics if the contiguous stride computation overflows `usize`. This can
    /// only happen for shapes whose size is near `usize::MAX`, which
    /// [`Shape::new`] already rejects via its own overflow check; in practice
    /// this panic is unreachable for valid [`Shape`]s.
    pub fn contiguous(shape: Shape) -> Self {
        let strides = contiguous_strides(shape.dims());
        Self {
            shape,
            strides,
            offset: 0,
        }
    }

    /// Build a layout from an arbitrary `shape`, `strides`, and `offset`.
    ///
    /// Unlike [`Layout::contiguous`], this permits non-contiguous or
    /// overlapping layouts (for example the result of a slice or a broadcast).
    /// `strides` must have exactly `shape.rank()` entries.
    pub fn from_parts(
        shape: Shape,
        strides: Vec<usize>,
        offset: usize,
    ) -> Result<Self, LayoutError> {
        if strides.len() != shape.rank() {
            return Err(LayoutError::StridesLenMismatch {
                expected: shape.rank(),
                actual: strides.len(),
            });
        }

        Ok(Self {
            shape,
            strides,
            offset,
        })
    }

    /// A total view of the shape, assuming a contiguous buffer. Skip validation.
    ///
    /// # Safety
    ///
    /// `strides.len()` must equal `shape.rank()`. The caller is responsible for
    /// any bounds guarantees the resulting strides are expected to uphold.
    pub unsafe fn from_parts_unchecked(shape: Shape, strides: Vec<usize>, offset: usize) -> Self {
        Self {
            shape,
            strides,
            offset,
        }
    }

    /// The layout `self` broadcast against `shape` along trailing dimensions.
    ///
    /// A dimension of `self` is compatible with the corresponding dimension of
    /// `shape` when it is equal, or when it is `1` (in which case it is
    /// broadcast by giving it stride `0`). `shape` may have more dimensions
    /// than `self`, in which case leading dimensions are added with stride `0`.
    ///
    /// Returns [`LayoutError::BroadcastIncompatible`] when a non-`1` dimension
    /// mismatches.
    pub fn broadcast(&self, shape: Shape) -> Result<Self, LayoutError> {
        let target_rank = shape.rank();
        let src_rank = self.rank();

        if target_rank < src_rank {
            // Broadcasting right-aligns dims, so a source with more dims than
            // the target can never match: its leading axes have no destination.
            let excess = src_rank - target_rank;
            let dim = self.shape.dims()[excess - 1];
            return Err(LayoutError::BroadcastIncompatible {
                axis: 0,
                dim,
                other: shape.dims().first().copied().unwrap_or(1),
            });
        }

        // Number of leading dimensions to prepend (stride 0).
        let prepend = target_rank - src_rank;
        let mut strides = Vec::with_capacity(target_rank);
        strides.extend(std::iter::repeat_n(0, prepend));

        let target_dims = shape.dims();
        let src_dims = self.shape.dims();

        for axis in 0..src_rank {
            let src_dim = src_dims[axis];
            let target_dim = target_dims[prepend + axis];

            if src_dim == target_dim {
                strides.push(self.strides[axis]);
            } else if src_dim == 1 {
                strides.push(0);
            } else {
                return Err(LayoutError::BroadcastIncompatible {
                    axis: prepend + axis,
                    dim: src_dim,
                    other: target_dim,
                });
            }
        }

        Ok(Self {
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// Broadcast this layout and `other` to a common shape.
    ///
    /// This is the primitive the tensor layer uses to prepare two operands for
    /// a binary operation: compute the broadcast shape of the two, then
    /// broadcast each operand to it (using stride-`0` expansion, so no data is
    /// copied). Returns the two broadcast layouts alongside the shared result
    /// shape.
    ///
    /// Returns [`LayoutError::BroadcastIncompatible`] if the two shapes cannot
    /// be broadcast together. Unlike [`Layout::broadcast`], either operand may
    /// have fewer dimensions; the shorter one is right-aligned and prepended
    /// with size-`1` axes as needed.
    pub fn broadcast_pair(&self, other: &Layout) -> Result<(Layout, Layout, Shape), LayoutError> {
        let common = broadcast_shape(self.shape(), other.shape())?;
        let a = self.broadcast(common.clone())?;
        let b = other.broadcast(common.clone())?;
        Ok((a, b, common))
    }

    /// The shape of the layout.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The strides, one per axis, in element units.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The offset of element `[0, 0, .., 0]` within the backing buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// The total number of elements.
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Whether the layout contains zero elements (some dimension is `0`).
    pub fn is_empty(&self) -> bool {
        self.shape.is_empty()
    }

    /// Whether the layout is a scalar (rank 0).
    pub fn is_scalar(&self) -> bool {
        self.shape.is_scalar()
    }

    /// Whether the layout is C-contiguous (row-major) and non-overlapping.
    ///
    /// A layout is contiguous when each axis's stride equals the product of the
    /// dimensions of the trailing axes. As special cases matching NumPy/torch:
    /// a size-1 axis never breaks contiguity regardless of its stride, and no
    /// axis may have stride `0` unless the whole tensor has at most one
    /// element.
    pub fn is_contiguous(&self) -> bool {
        let dims = self.shape.dims();
        let n = dims.len();

        if n == 0 {
            return true;
        }

        let mut expected = 1usize;
        for i in (0..n).rev() {
            let dim = dims[i];
            let stride = self.strides[i];

            if dim == 1 {
                continue;
            }

            if dim == 0 {
                return false;
            }

            if stride != expected {
                return false;
            }

            if let Some(next) = expected.checked_mul(dim) {
                expected = next;
            } else {
                // The contiguous product overflows; only reachable with an
                // enormous shape that `Shape::new` rejects.
                return false;
            }
        }

        true
    }

    /// Whether the layout uses stride-`0` broadcasting on any dimension > 1.
    pub fn is_broadcast(&self) -> bool {
        self.shape
            .dims()
            .iter()
            .zip(&self.strides)
            .any(|(&dim, &stride)| dim > 1 && stride == 0)
    }

    // ------------------------------------------------------------------
    // Index <-> offset mapping
    // ------------------------------------------------------------------

    /// The linear offset of the element at `indices`.
    ///
    /// Returns [`LayoutError::BadIndexRank`] if `indices.len()` differs from
    /// [`Layout::rank`], [`LayoutError::IndexOutOfBound`] if any index is
    /// outside its dimension, and [`LayoutError::Overflow`] if the linear
    /// offset arithmetic overflows `usize`.
    pub fn offset_of(&self, indices: &[usize]) -> Result<usize, LayoutError> {
        let rank = self.rank();
        if indices.len() != rank {
            return Err(LayoutError::BadIndexRank {
                expected: rank,
                actual: indices.len(),
            });
        }

        let dims = self.shape.dims();
        let mut offset = self.offset;

        for (axis, (&idx, &dim)) in indices.iter().zip(dims).enumerate() {
            if idx >= dim {
                return Err(LayoutError::IndexOutOfBound {
                    axis,
                    index: idx,
                    size: dim,
                });
            }

            let delta = idx
                .checked_mul(self.strides[axis])
                .ok_or(LayoutError::Overflow {
                    operation: "offset_of stride multiply",
                })?;

            offset = offset.checked_add(delta).ok_or(LayoutError::Overflow {
                operation: "offset_of accumulate",
            })?;
        }

        Ok(offset)
    }

    /// The linear offset of the element at `indices`, skipping all checks.
    ///
    /// # Safety
    ///
    /// `indices.len()` must equal [`Layout::rank`] and every index must be
    /// strictly less than its dimension. The result must also fit in `usize`;
    /// violating any of these is undefined behavior.
    pub unsafe fn offset_of_unchecked(&self, indices: &[usize]) -> usize {
        let dims = self.shape.dims();
        let mut offset = self.offset;

        for (axis, (&idx, _)) in indices.iter().zip(dims).enumerate() {
            offset += idx * self.strides[axis];
        }

        offset
    }

    /// An iterator over the linear offset of every element in row-major order.
    ///
    /// Yields exactly [`Layout::size`] offsets. This is the checked variant;
    /// see [`Layout::offsets_unchecked`] for a hot-path alternative.
    ///
    /// # Panics
    ///
    /// Panics if the offset arithmetic overflows, which is only reachable for
    /// shapes near `usize::MAX`.
    pub fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        let rank = self.rank();
        let dims = self.shape.dims().to_vec();
        (0..self.size()).map(move |mut i| {
            let mut offset = self.offset;
            for axis in (0..rank).rev() {
                let dim = dims[axis];
                let idx = if dim == 0 { 0 } else { i % dim };
                offset += idx * self.strides[axis];
                i /= dim.max(1);
            }
            offset
        })
    }

    /// As [`Layout::offsets`], but without overflow checks.
    ///
    /// # Safety
    ///
    /// The caller must ensure the offset arithmetic cannot overflow; use the
    /// checked [`Layout::offsets`] when this is not known.
    pub unsafe fn offsets_unchecked(&self) -> impl Iterator<Item = usize> + '_ {
        let rank = self.rank();
        let dims = self.shape.dims().to_vec();
        (0..self.size()).map(move |mut i| {
            let mut offset = self.offset;
            for axis in (0..rank).rev() {
                let dim = dims[axis];
                let idx = if dim == 0 { 0 } else { i % dim };
                offset += idx * self.strides[axis];
                i /= dim.max(1);
            }
            offset
        })
    }

    /// An iterator over the index tuple of every element in row-major order.
    ///
    /// The `i`-th tuple corresponds exactly to the `i`-th element of
    /// [`Layout::offsets`], making it easy to pair coordinates with strides.
    pub fn indices(&self) -> impl Iterator<Item = Vec<usize>> + '_ {
        let rank = self.rank();
        let dims = self.shape.dims().to_vec();
        (0..self.size()).map(move |mut i| {
            let mut idxs = vec![0usize; rank];
            for axis in (0..rank).rev() {
                let dim = dims[axis];
                let idx = if dim == 0 { 0 } else { i % dim };
                idxs[axis] = idx;
                i /= dim.max(1);
            }
            idxs
        })
    }

    // ------------------------------------------------------------------
    // Shape transforms
    // ------------------------------------------------------------------

    /// Swap the two axes `a` and `b`.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if a >= rank {
            return Err(LayoutError::BadAxis { axis: a, rank });
        }
        if b >= rank {
            return Err(LayoutError::BadAxis { axis: b, rank });
        }

        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(a, b);
        // SAFETY: `perm` is a valid permutation by construction.
        Ok(unsafe { self.permute_unchecked(&perm) })
    }

    /// Permute the axes according to `perm`.
    ///
    /// `perm` must be a permutation of `0..rank`: it must have length `rank`,
    /// contain every axis exactly once, and contain no out-of-range values.
    pub fn permute(&self, perm: &[usize]) -> Result<Self, LayoutError> {
        let rank = self.rank();
        let mut seen = vec![false; rank];

        if perm.len() != rank {
            return Err(LayoutError::BadPermutation {
                perm: perm.to_vec(),
                rank,
            });
        }

        for &axis in perm {
            if axis >= rank || seen[axis] {
                return Err(LayoutError::BadPermutation {
                    perm: perm.to_vec(),
                    rank,
                });
            }
            seen[axis] = true;
        }

        // SAFETY: `perm` validated as a full permutation above.
        Ok(unsafe { self.permute_unchecked(perm) })
    }

    /// Permute axes without validating `perm`.
    ///
    /// # Safety
    ///
    /// `perm` must be a permutation of `0..rank` of length `rank`.
    pub unsafe fn permute_unchecked(&self, perm: &[usize]) -> Self {
        let mut dims = vec![0usize; perm.len()];
        let mut strides = vec![0usize; perm.len()];

        for (out, &axis) in perm.iter().enumerate() {
            dims[out] = self.shape.dims()[axis];
            strides[out] = self.strides[axis];
        }

        Self {
            // SAFETY: permuting reorders the dims without changing their
            // product, so `self.size()` is still the product of `dims`.
            shape: unsafe { Shape::new_unchecked(self.size(), dims) },
            strides,
            offset: self.offset,
        }
    }

    /// Drop all size-1 axes.
    pub fn squeeze(&self) -> Self {
        // SAFETY: dropping size-1 axes does not change the element count; the
        // new shape remains consistent with `size`.
        unsafe { self.squeeze_unchecked() }
    }

    /// Drop the size-1 axis at `axis`.
    ///
    /// Returns [`LayoutError::SqueezeNonSingleton`] if that axis has a
    /// dimension other than `1`.
    pub fn squeeze_axis(&self, axis: usize) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if axis >= rank {
            return Err(LayoutError::BadAxis { axis, rank });
        }

        let dim = self.shape.dims()[axis];
        if dim != 1 {
            return Err(LayoutError::SqueezeNonSingleton { axis, dim });
        }

        let dims = remove_index(self.shape.dims(), axis);
        let strides = remove_index(&self.strides, axis);

        Ok(Self {
            // SAFETY: removed a size-1 axis, so `size` is unchanged and still
            // the product of `dims`.
            shape: unsafe { Shape::new_unchecked(self.size(), dims) },
            strides,
            offset: self.offset,
        })
    }

    /// Drop all size-1 axes without checking (private fast path).
    ///
    /// # Safety
    ///
    /// Dropping only size-1 axes keeps `size` equal to the product of the
    /// resulting dims; the caller relies on this invariant.
    unsafe fn squeeze_unchecked(&self) -> Self {
        let mut dims = Vec::with_capacity(self.rank());
        let mut strides = Vec::with_capacity(self.rank());

        for (&d, &s) in self.shape.dims().iter().zip(&self.strides) {
            if d != 1 {
                dims.push(d);
                strides.push(s);
            }
        }

        Self {
            // SAFETY: dropping only size-1 axes leaves the product (and thus
            // `size`) unchanged.
            shape: unsafe { Shape::new_unchecked(self.size(), dims) },
            strides,
            offset: self.offset,
        }
    }

    /// Insert a new size-1 axis at `axis` (allowed up to and including `rank`).
    ///
    /// The inserted axis is assigned stride `1`, the conventional stride for a
    /// fresh singleton dimension. Because its dimension is `1`, the exact
    /// stride does not affect the physical offset of any element.
    pub fn unsqueeze(&self, axis: usize) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if axis > rank {
            return Err(LayoutError::BadAxis { axis, rank });
        }

        let mut dims = Vec::with_capacity(rank + 1);
        dims.extend_from_slice(self.shape.dims());
        dims.insert(axis, 1);

        let mut strides = Vec::with_capacity(rank + 1);
        strides.extend_from_slice(&self.strides);
        strides.insert(axis, 1);

        Ok(Self {
            // SAFETY: inserting a size-1 axis preserves size (multiplies by 1).
            shape: unsafe { Shape::new_unchecked(self.size(), dims) },
            strides,
            offset: self.offset,
        })
    }

    /// Insert a new size-1 axis at `axis` without validating `axis`.
    ///
    /// # Safety
    ///
    /// `axis` must be `<= rank`.
    pub unsafe fn unsqueeze_unchecked(&self, axis: usize) -> Self {
        let mut dims = Vec::with_capacity(self.rank() + 1);
        dims.extend_from_slice(self.shape.dims());
        dims.insert(axis, 1);

        let mut strides = Vec::with_capacity(self.rank() + 1);
        strides.extend_from_slice(&self.strides);
        strides.insert(axis, 1);

        Self {
            // SAFETY: inserting a size-1 axis multiplies the product by 1, so
            // `size` is unchanged.
            shape: unsafe { Shape::new_unchecked(self.size(), dims) },
            strides,
            offset: self.offset,
        }
    }

    /// Reinterpret a contiguous layout into `dims` of equal total size.
    ///
    /// This is a view (zero-copy) operation and so requires the layout to be
    /// contiguous; otherwise it returns [`LayoutError::NotContiguous`]. The
    /// product of `dims` must equal [`Layout::size`].
    pub fn reshape(&self, dims: impl Into<Vec<usize>>) -> Result<Self, LayoutError> {
        if !self.is_contiguous() {
            return Err(LayoutError::NotContiguous);
        }

        let shape = Shape::new(dims)?;
        Ok(Layout::contiguous(shape))
    }

    /// Collapse the layout to rank 1 (equivalent to `reshape(&[size])`).
    pub fn flatten(&self) -> Result<Self, LayoutError> {
        self.reshape([self.size()])
    }

    /// Collapse axes `axis..` into a single axis, keep leading axes intact.
    pub fn flatten_from(&self, axis: usize) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if axis > rank {
            return Err(LayoutError::BadAxis { axis, rank });
        }

        let dims = self.shape.dims();
        let leading: Vec<usize> = dims[..axis].to_vec();
        let trailing_product = dims[axis..].iter().product::<usize>();

        let mut new_dims = leading;
        new_dims.push(trailing_product);

        self.reshape(new_dims)
    }

    /// A contiguous layout with the same shape as `self`.
    ///
    /// Returns `self` unchanged if it is already contiguous.
    pub fn as_contiguous(&self) -> Self {
        if self.is_contiguous() {
            self.clone()
        } else {
            Layout::contiguous(self.shape.clone())
        }
    }

    // ------------------------------------------------------------------
    // Slicing and indexing (zero-copy views)
    // ------------------------------------------------------------------

    /// A zero-copy view over the given per-axis `ranges`.
    ///
    /// `ranges.len()` must equal [`Layout::rank`]. Each range must lie within
    /// its axis's dimension; a step shrinks the dimension to `range.len()`.
    pub fn slice(&self, ranges: &[Range<usize>]) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if ranges.len() != rank {
            return Err(LayoutError::BadIndexRank {
                expected: rank,
                actual: ranges.len(),
            });
        }

        let dims = self.shape.dims();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        let mut offset = self.offset;

        for axis in 0..rank {
            let dim = dims[axis];
            let stride = self.strides[axis];
            let range = &ranges[axis];

            if range.start > range.end || range.end > dim {
                return Err(LayoutError::IndexOutOfBound {
                    axis,
                    index: range.end,
                    size: dim,
                });
            }

            let len = range.end - range.start;
            new_dims.push(len);
            new_strides.push(stride);
            offset = offset
                .checked_add(
                    range
                        .start
                        .checked_mul(stride)
                        .ok_or(LayoutError::Overflow {
                            operation: "slice offset",
                        })?,
                )
                .ok_or(LayoutError::Overflow {
                    operation: "slice offset",
                })?;
        }

        let shape = Shape::new(new_dims)?;

        Ok(Self {
            shape,
            strides: new_strides,
            offset,
        })
    }

    /// A zero-copy view dropping `axis` at position `index` (like NumPy `x[i]`).
    ///
    /// Shifts `offset` by `index * strides[axis]` and removes the axis.
    pub fn index(&self, axis: usize, index: usize) -> Result<Self, LayoutError> {
        let rank = self.rank();
        if axis >= rank {
            return Err(LayoutError::BadAxis { axis, rank });
        }

        let dim = self.shape.dims()[axis];
        if index >= dim {
            return Err(LayoutError::IndexOutOfBound {
                axis,
                index,
                size: dim,
            });
        }

        // SAFETY: `axis` and `index` are bounds-checked above, and the offset
        // shift `index * strides[axis]` cannot overflow because `offset_of`
        // accepts the same shape under its own checked arithmetic.
        Ok(unsafe { self.index_unchecked(axis, index) })
    }

    /// Drop `axis` at `index` without bounds checks.
    ///
    /// # Safety
    ///
    /// `axis < rank` and `index < dims[axis]`, and the offset adjustment must
    /// not overflow.
    pub unsafe fn index_unchecked(&self, axis: usize, index: usize) -> Self {
        let dims = remove_index(self.shape.dims(), axis);
        let strides = remove_index(&self.strides, axis);
        let offset = self.offset + index * self.strides[axis];

        Self {
            // SAFETY: `dims` is the source dims minus `axis`, so its product is
            // exactly `size / dims[axis]`, which is the correct new size.
            shape: unsafe { Shape::new_unchecked(dims.iter().product(), dims) },
            strides,
            offset,
        }
    }

    /// Slice without bounds or rank checks (private fast path).
    ///
    /// # Safety
    ///
    /// `ranges.len() == rank`, every range lies within its dimension, and the
    /// resulting offset/strides must be valid.
    pub unsafe fn slice_unchecked(&self, ranges: &[Range<usize>]) -> Self {
        let rank = self.rank();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        let mut offset = self.offset;

        for axis in 0..rank {
            let stride = self.strides[axis];
            let range = &ranges[axis];
            new_dims.push(range.end - range.start);
            new_strides.push(stride);
            offset += range.start * stride;
        }

        Self {
            // SAFETY: each `new_dims[i]` is the length of its range, so the
            // product equals the number of elements in the sliced view.
            shape: unsafe { Shape::new_unchecked(new_dims.iter().product(), new_dims) },
            strides: new_strides,
            offset,
        }
    }
}

/// Compute the row-major strides for `dims`.
///
/// The last axis has stride `1`; each earlier axis multiplies by the product
/// of the trailing dimensions.
fn contiguous_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len()).rev().skip(1) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    strides
}

fn remove_index(slice: &[usize], index: usize) -> Vec<usize> {
    slice
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != index)
        .map(|(_, &v)| v)
        .collect()
}

/// The broadcast shape of two shapes: elementwise `max` over right-aligned
/// dimensions, where a dimension of `1` is compatible with any value.
///
/// Returns [`LayoutError::BroadcastIncompatible`] when two non-`1` dimensions
/// differ at the same aligned position.
fn broadcast_shape(a: &Shape, b: &Shape) -> Result<Shape, LayoutError> {
    let rank = a.rank().max(b.rank());
    let a_dims = a.dims();
    let b_dims = b.dims();
    let mut dims = Vec::with_capacity(rank);

    let a_off = rank - a_dims.len();
    let b_off = rank - b_dims.len();

    for axis in 0..rank {
        let da = if axis < a_off {
            1
        } else {
            a_dims[axis - a_off]
        };
        let db = if axis < b_off {
            1
        } else {
            b_dims[axis - b_off]
        };

        let dim = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(LayoutError::BroadcastIncompatible {
                axis,
                dim: da,
                other: db,
            });
        };

        dims.push(dim);
    }

    Shape::new(dims)
}

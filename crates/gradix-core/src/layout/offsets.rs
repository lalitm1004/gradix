//! Row-major offset iteration for [`Layout`].

use crate::layout::Layout;

/// Incremental row-major offset iterator over a [`Layout`].
///
/// Contiguous layouts need only an addition per element, so they take a fast
/// path that walks a running `linear` counter. General (non-contiguous,
/// broadcast, or sliced) layouts advance coordinates with carries instead of
/// decoding every linear index with division and remainder.
///
/// The `CHECKED` const parameter selects between [`Layout::offsets`] and
/// [`Layout::offsets_unchecked`]. When `true`, any offset arithmetic that
/// would overflow `usize` panics (the checked contract); when `false`,
/// arithmetic is performed unchecked and overflowing input is the caller's
/// responsibility to rule out.
pub(super) struct Offsets<const CHECKED: bool> {
    /// Per-axis dimensions, copied from the layout's shape.
    dims: Vec<usize>,
    /// Per-axis strides, copied from the layout.
    strides: Vec<usize>,
    /// The current coordinate along each axis, advanced in row-major order.
    coords: Vec<usize>,
    /// The linear offset of the next element to yield.
    offset: usize,
    /// Running element counter for the contiguous fast path.
    linear: usize,
    /// Number of elements left to yield.
    remaining: usize,
    /// Whether the layout is contiguous, enabling the `linear` fast path.
    contiguous: bool,
}

impl<const CHECKED: bool> Offsets<CHECKED> {
    /// Build an iterator over every element of `layout` in row-major order.
    pub(super) fn new(layout: &Layout) -> Self {
        Self {
            dims: layout.shape().dims().to_vec(),
            strides: layout.strides().to_vec(),
            coords: vec![0; layout.rank()],
            offset: layout.offset(),
            linear: 0,
            remaining: layout.size(),
            contiguous: layout.is_contiguous(),
        }
    }

    /// `a + b`, panicking on overflow when [`CHECKED`] is set.
    #[inline]
    fn add(a: usize, b: usize) -> usize {
        if CHECKED {
            a.checked_add(b)
                .expect("offset arithmetic overflowed usize")
        } else {
            a + b
        }
    }

    /// `a - b`, panicking on underflow when [`CHECKED`] is set.
    #[inline]
    fn sub(a: usize, b: usize) -> usize {
        if CHECKED {
            a.checked_sub(b)
                .expect("offset arithmetic overflowed usize")
        } else {
            a - b
        }
    }

    /// `a * b`, panicking on overflow when [`CHECKED`] is set.
    #[inline]
    fn mul(a: usize, b: usize) -> usize {
        if CHECKED {
            a.checked_mul(b)
                .expect("offset arithmetic overflowed usize")
        } else {
            a * b
        }
    }
}

impl<const CHECKED: bool> Iterator for Offsets<CHECKED> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;

        // Contiguous fast path: consecutive elements differ by exactly one.
        if self.contiguous {
            let result = Self::add(self.offset, self.linear);
            self.linear = Self::add(self.linear, 1);
            return Some(result);
        }

        // General path: advance the coordinate counter with carries, tracking
        // the running offset so we never decode a full linear index.
        let result = self.offset;
        if self.remaining != 0 {
            for axis in (0..self.dims.len()).rev() {
                self.coords[axis] = Self::add(self.coords[axis], 1);
                self.offset = Self::add(self.offset, self.strides[axis]);
                if self.coords[axis] < self.dims[axis] {
                    break;
                }
                self.coords[axis] = 0;
                self.offset =
                    Self::sub(self.offset, Self::mul(self.dims[axis], self.strides[axis]));
            }
        }
        Some(result)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<const CHECKED: bool> ExactSizeIterator for Offsets<CHECKED> {}

#[cfg(test)]
mod tests;

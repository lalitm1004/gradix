use crate::backend::traits::{
    ActivationOps, Backend, BackendDevice, EqOps, FloatOps, FloatPredicateOps, IntegerOps,
    NumericOps, OrdOps, ReductionOps, SelectOps, SignedOps,
};
use crate::dtype::traits::{Element, Float, Integer, Numeric, Signed};
use crate::layout::Layout;

/// A single-threaded CPU backend.
///
/// Storage is a plain `Vec<T>`; the "device" is the unit type (there is no
/// device distinction on the CPU). Every operation is implemented as a direct
/// loop over the layout's offsets, making this a straightforward reference
/// implementation and a baseline for correctness testing.
#[derive(Debug, Clone, Copy)]
pub struct CpuSequential;

impl BackendDevice for CpuSequential {
    type Device = ();
}

impl<T: Element> Backend<T> for CpuSequential {
    type Storage = Vec<T>;

    fn from_slice(data: &[T], _device: &()) -> Vec<T> {
        data.to_vec()
    }

    fn full(value: T, len: usize, _device: &()) -> Vec<T> {
        vec![value; len]
    }

    fn to_vec(storage: &Vec<T>) -> Vec<T> {
        storage.clone()
    }

    fn len(storage: &Vec<T>) -> usize {
        storage.len()
    }

    fn compact(storage: &Vec<T>, layout: Layout) -> Vec<T> {
        if layout.is_contiguous() {
            let start = layout.offset();
            storage[start..start + layout.size()].to_vec()
        } else {
            layout.offsets().map(|i| storage[i]).collect()
        }
    }
}

impl<T: Numeric> NumericOps<T> for CpuSequential {
    fn add(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x + y)
    }

    fn sub(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x - y)
    }

    fn mul(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x * y)
    }

    fn div(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x / y)
    }

    fn rem(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x % y)
    }

    fn min(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x.min(y))
    }

    fn max(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x.max(y))
    }

    fn clamp(a: &Vec<T>, al: &Layout, lo: T, hi: T) -> Vec<T> {
        map(a, al, |x| x.clamp(lo, hi))
    }

    fn add_scalar(a: &Vec<T>, al: &Layout, s: T) -> Vec<T> {
        map(a, al, |x| x + s)
    }

    fn sub_scalar(a: &Vec<T>, al: &Layout, s: T) -> Vec<T> {
        map(a, al, |x| x - s)
    }

    fn mul_scalar(a: &Vec<T>, al: &Layout, s: T) -> Vec<T> {
        map(a, al, |x| x * s)
    }

    fn div_scalar(a: &Vec<T>, al: &Layout, s: T) -> Vec<T> {
        map(a, al, |x| x / s)
    }

    fn add_inplace(a: &mut Vec<T>, b: &Vec<T>, bl: &Layout) {
        zip_inplace(a, b, bl, |x, y| x + y);
    }

    fn sub_inplace(a: &mut Vec<T>, b: &Vec<T>, bl: &Layout) {
        zip_inplace(a, b, bl, |x, y| x - y);
    }

    fn mul_inplace(a: &mut Vec<T>, b: &Vec<T>, bl: &Layout) {
        zip_inplace(a, b, bl, |x, y| x * y);
    }

    fn div_inplace(a: &mut Vec<T>, b: &Vec<T>, bl: &Layout) {
        zip_inplace(a, b, bl, |x, y| x / y);
    }

    fn rem_inplace(a: &mut Vec<T>, b: &Vec<T>, bl: &Layout) {
        zip_inplace(a, b, bl, |x, y| x % y);
    }

    fn add_scalar_inplace(a: &mut Vec<T>, s: T) {
        for x in a {
            *x += s;
        }
    }

    fn sub_scalar_inplace(a: &mut Vec<T>, s: T) {
        for x in a {
            *x -= s;
        }
    }

    fn mul_scalar_inplace(a: &mut Vec<T>, s: T) {
        for x in a {
            *x *= s;
        }
    }

    fn div_scalar_inplace(a: &mut Vec<T>, s: T) {
        for x in a {
            *x /= s;
        }
    }

    fn matmul(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        matmul(a, al, b, bl, |x, y| x * y, |x, y| x + y, T::ZERO)
    }
}

impl<T: Integer> IntegerOps<T> for CpuSequential {
    fn bitand(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x & y)
    }

    fn bitor(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x | y)
    }

    fn bitxor(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<T> {
        zip_map(a, al, b, bl, |x, y| x ^ y)
    }

    fn shl(a: &Vec<T>, al: &Layout, shift: u32) -> Vec<T> {
        map(a, al, |x| x << shift)
    }

    fn shr(a: &Vec<T>, al: &Layout, shift: u32) -> Vec<T> {
        map(a, al, |x| x >> shift)
    }
}

impl<T: Signed> SignedOps<T> for CpuSequential {
    fn neg(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| -x)
    }

    fn abs(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.abs())
    }

    fn signum(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.signum())
    }
}

impl<T: Float> FloatOps<T> for CpuSequential {
    fn sqrt(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.sqrt())
    }

    fn rsqrt(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.rsqrt())
    }

    fn exp(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.exp())
    }

    fn ln(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.ln())
    }

    fn powi(a: &Vec<T>, al: &Layout, n: i32) -> Vec<T> {
        map(a, al, |x| x.powi(n))
    }

    fn powf(a: &Vec<T>, al: &Layout, n: T) -> Vec<T> {
        map(a, al, |x| x.powf(n))
    }

    fn floor(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.floor())
    }

    fn ceil(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.ceil())
    }

    fn round(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.round())
    }

    fn tanh(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.tanh())
    }

    fn sinh(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.sinh())
    }

    fn cosh(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.cosh())
    }

    fn sin(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.sin())
    }

    fn cos(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.cos())
    }

    fn tan(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.tan())
    }

    fn log2(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.log2())
    }

    fn log10(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.log10())
    }

    fn exp2(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.exp2())
    }

    fn recip(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.recip())
    }

    fn ln_1p(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.ln_1p())
    }

    fn exp_m1(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.exp_m1())
    }

    fn mean(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        // `sum` then divide by the number of elements in the reduced axes.
        let sum = reduce(a, al, axes, Some(T::ZERO), |acc, x| acc + x);
        let count = reduce_count(al, axes);
        sum.into_iter().map(|s| s / T::from_usize(count)).collect()
    }
}

impl<T: Numeric> ReductionOps<T> for CpuSequential {
    fn sum(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        reduce(a, al, axes, Some(T::ZERO), |acc, x| acc + x)
    }

    fn prod(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        reduce(a, al, axes, Some(T::ONE), |acc, x| acc * x)
    }

    fn amin(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        reduce(a, al, axes, None, |acc, x| acc.min(x))
    }

    fn amax(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        reduce(a, al, axes, None, |acc, x| acc.max(x))
    }
}

impl<T: Float> ActivationOps<T> for CpuSequential {
    fn sigmoid(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x.sigmoid())
    }

    fn relu(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| if x > T::ZERO { x } else { T::ZERO })
    }

    fn silu(a: &Vec<T>, al: &Layout) -> Vec<T> {
        map(a, al, |x| x * x.sigmoid())
    }

    fn leaky_relu(a: &Vec<T>, al: &Layout, alpha: T) -> Vec<T> {
        map(a, al, |x| if x > T::ZERO { x } else { alpha * x })
    }

    fn elu(a: &Vec<T>, al: &Layout, alpha: T) -> Vec<T> {
        map(a, al, |x| if x > T::ZERO { x } else { alpha * x.exp_m1() })
    }

    fn gelu(a: &Vec<T>, al: &Layout) -> Vec<T> {
        // tanh approximation of the Gaussian CDF: 0.5*x*(1+tanh(c*(x+0.044715*x^3)))
        // with c = sqrt(2/pi). Good to ~1e-3 and avoids an erf dependency.
        map(a, al, |x| gelu_tanh(x))
    }

    fn softmax(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        softmax(a, al, axes, false)
    }

    fn log_softmax(a: &Vec<T>, al: &Layout, axes: &[usize]) -> Vec<T> {
        softmax(a, al, axes, true)
    }
}

impl<T: Element> EqOps<T> for CpuSequential {
    fn eq(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x == y)
    }

    fn ne(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x != y)
    }
}

impl<T: Numeric> OrdOps<T> for CpuSequential {
    fn lt(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x < y)
    }

    fn le(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x <= y)
    }

    fn gt(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x > y)
    }

    fn ge(a: &Vec<T>, al: &Layout, b: &Vec<T>, bl: &Layout) -> Vec<bool> {
        zip_map(a, al, b, bl, |x, y| x >= y)
    }
}

impl<T: Float> FloatPredicateOps<T> for CpuSequential {
    fn is_nan(a: &Vec<T>, al: &Layout) -> Vec<bool> {
        map(a, al, |x| x.is_nan())
    }

    fn is_finite(a: &Vec<T>, al: &Layout) -> Vec<bool> {
        map(a, al, |x| x.is_finite())
    }
}

impl<T: Element> SelectOps<T> for CpuSequential {
    fn select(
        cond: &Vec<bool>,
        cond_l: &Layout,
        a: &Vec<T>,
        al: &Layout,
        b: &Vec<T>,
        bl: &Layout,
    ) -> Vec<T> {
        if cond_l.is_contiguous() && al.is_contiguous() && bl.is_contiguous() {
            let size = cond_l.size().min(al.size()).min(bl.size());
            let cond_start = cond_l.offset();
            let a_start = al.offset();
            let b_start = bl.offset();
            return cond[cond_start..cond_start + size]
                .iter()
                .zip(&a[a_start..a_start + size])
                .zip(&b[b_start..b_start + size])
                .map(|((&choose_a, &av), &bv)| if choose_a { av } else { bv })
                .collect();
        }
        cond_l
            .offsets()
            .zip(al.offsets())
            .zip(bl.offsets())
            .map(|((ci, ai), bi)| if cond[ci] { a[ai] } else { b[bi] })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Apply `f` to each element of `a` under `al`, producing a contiguous result.
fn map<T: Element, U>(a: &[T], al: &Layout, f: impl Fn(T) -> U) -> Vec<U> {
    if al.is_contiguous() {
        let start = al.offset();
        a[start..start + al.size()].iter().map(|&x| f(x)).collect()
    } else {
        al.offsets().map(|i| f(a[i])).collect()
    }
}

/// Apply `f` pairwise to elements of two broadcast layouts, producing a
/// contiguous result.
fn zip_map<T: Element, U>(
    a: &[T],
    al: &Layout,
    b: &[T],
    bl: &Layout,
    f: impl Fn(T, T) -> U,
) -> Vec<U> {
    if al.is_contiguous() && bl.is_contiguous() {
        let size = al.size().min(bl.size());
        let a_start = al.offset();
        let b_start = bl.offset();
        return a[a_start..a_start + size]
            .iter()
            .zip(&b[b_start..b_start + size])
            .map(|(&x, &y)| f(x, y))
            .collect();
    }
    al.offsets()
        .zip(bl.offsets())
        .map(|(i, j)| f(a[i], b[j]))
        .collect()
}

/// Apply `f` pairwise into `a` (which must already be contiguous and the
/// broadcast result shape), reading `b` under `bl`.
fn zip_inplace<T: Element>(a: &mut [T], b: &[T], bl: &Layout, f: impl Fn(T, T) -> T) {
    if bl.is_contiguous() {
        let start = bl.offset();
        let len = a.len().min(bl.size());
        for (x, &y) in a.iter_mut().zip(&b[start..start + len]) {
            *x = f(*x, y);
        }
        return;
    }
    for (a, j) in a.iter_mut().zip(bl.offsets()) {
        *a = f(*a, b[j]);
    }
}

/// Reduce `a` over the given `axes` with an associative `f`.
///
/// `init` is the fold identity for commutative reductions (`sum`, `prod`).
/// Pass `None` for extremal reductions (`min`, `max`), which seed each cell
/// with its first element instead of a sentinel.
///
/// The reduced axes are removed from the result; the remaining axes are kept
/// in order, producing a contiguous buffer.
fn reduce<T: Element>(
    a: &[T],
    al: &Layout,
    axes: &[usize],
    init: Option<T>,
    f: impl Fn(T, T) -> T,
) -> Vec<T> {
    let dims = al.shape().dims();
    let rank = dims.len();

    let reduced = normalize_axes(axes, rank);
    let mut is_reduced = vec![false; rank];
    for &axis in &reduced {
        is_reduced[axis] = true;
    }

    // Output dims: all axes not reduced.
    let out_dims: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_reduced[i])
        .map(|(_, &d)| d)
        .collect();
    let out_size: usize = out_dims.iter().product::<usize>();

    // A contiguous reduction over a suffix is a collection of contiguous
    // chunks. This covers full reductions and the common last-axis case.
    let suffix_start = rank - reduced.len();
    let reduces_suffix = (0..rank).all(|axis| is_reduced[axis] == (axis >= suffix_start));
    if al.is_contiguous() && reduces_suffix {
        let reduce_size: usize = dims[suffix_start..].iter().product();
        if reduce_size != 0 {
            let mut result = Vec::with_capacity(out_size);
            let start = al.offset();
            let input = &a[start..start + al.size()];
            for chunk in input.chunks_exact(reduce_size) {
                let value = match init {
                    Some(identity) => chunk.iter().copied().fold(identity, &f),
                    None => {
                        let mut values = chunk.iter().copied();
                        let first = values.next().unwrap();
                        values.fold(first, &f)
                    }
                };
                result.push(value);
            }
            return result;
        }
        if let Some(identity) = init {
            return vec![identity; out_size];
        }
    }

    // Initialize each cell to the identity, or leave it `None` so the first
    // element seeds it (for min/max).
    let mut out_strides = vec![0usize; rank];
    let mut output_stride = 1usize;
    for axis in (0..rank).rev() {
        if !is_reduced[axis] {
            out_strides[axis] = output_stride;
            output_stride *= dims[axis];
        }
    }

    if let Some(identity) = init {
        let mut out = vec![identity; out_size];
        for_each_reduction_index(
            dims,
            &out_strides,
            al.offsets().map(|i| a[i]),
            |out_idx, value| {
                out[out_idx] = f(out[out_idx], value);
            },
        );
        out
    } else {
        let mut out = vec![None; out_size];
        for_each_reduction_index(
            dims,
            &out_strides,
            al.offsets().map(|i| a[i]),
            |out_idx, value| {
                out[out_idx] = Some(match out[out_idx] {
                    Some(acc) => f(acc, value),
                    None => value,
                });
            },
        );
        out.into_iter().map(|o| o.unwrap()).collect()
    }
}

/// Visit values in row-major order while maintaining the corresponding output
/// cell with a coordinate odometer. Coordinates are allocated once per
/// reduction instead of once per input element.
fn for_each_reduction_index<T: Copy>(
    dims: &[usize],
    out_strides: &[usize],
    values: impl Iterator<Item = T>,
    mut f: impl FnMut(usize, T),
) {
    let mut coords = vec![0usize; dims.len()];
    let mut out_idx = 0usize;
    for value in values {
        f(out_idx, value);
        for axis in (0..dims.len()).rev() {
            let dim = dims[axis];
            if dim == 0 {
                break;
            }
            coords[axis] += 1;
            out_idx += out_strides[axis];
            if coords[axis] < dim {
                break;
            }
            coords[axis] = 0;
            out_idx -= dim * out_strides[axis];
        }
    }
}

/// The number of elements contributing to each reduction cell.
fn reduce_count(al: &Layout, axes: &[usize]) -> usize {
    let dims = al.shape().dims();
    let rank = dims.len();
    let reduced = normalize_axes(axes, rank);
    reduced
        .iter()
        .filter(|&&ax| ax < rank)
        .map(|&ax| dims[ax])
        .product()
}

/// Compute softmax (or log-softmax) over `axes` in a numerically stable way,
/// subtracting the per-cell maximum before exponentiating.
fn softmax<T: Float>(a: &[T], al: &Layout, axes: &[usize], log: bool) -> Vec<T> {
    let dims = al.shape().dims().to_vec();
    let rank = dims.len();
    let reduced = normalize_axes(axes, rank);

    // For each reduction cell, compute max and sum of exp(x - max).
    // First gather per-cell stats by enumerating elements once.
    let out_size: usize = al.size();
    let mut result = vec![T::ZERO; out_size];
    if out_size == 0 {
        return result;
    }

    // Group indices by their non-reduced coordinate.
    // We do a two-pass: pass 1 computes per-cell max; pass 2 accumulates.
    let cell_of = |coords: &[usize]| -> Vec<usize> {
        coords
            .iter()
            .enumerate()
            .filter(|&(ax, _)| !reduced.contains(&ax))
            .map(|(_, &c)| c)
            .collect()
    };
    let cell_dims: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter(|&(ax, _)| !reduced.contains(&ax))
        .map(|(_, &d)| d)
        .collect();
    let cell_count: usize = cell_dims.iter().product();

    // Pass 1: per-cell max.
    let mut maxes = vec![T::NEG_INFINITY; cell_count];
    for (i, &v) in a.iter().enumerate() {
        let coords = unravel(i, &dims);
        let cell = ravel(&cell_of(&coords), &cell_dims);
        if v > maxes[cell] || maxes[cell].is_nan() {
            maxes[cell] = v;
        }
    }

    // Pass 2: sum of exp(x - max).
    let mut sums = vec![T::ZERO; cell_count];
    for (i, &v) in a.iter().enumerate() {
        let coords = unravel(i, &dims);
        let cell = ravel(&cell_of(&coords), &cell_dims);
        sums[cell] += (v - maxes[cell]).exp();
    }

    // Pass 3: normalize.
    for i in 0..out_size {
        let coords = unravel(i, &dims);
        let cell = ravel(&cell_of(&coords), &cell_dims);
        let z = a[i] - maxes[cell];
        let log_prob = z - sums[cell].ln();
        result[i] = if log { log_prob } else { log_prob.exp() };
    }

    result
}

/// tanh approximation of GELU: `0.5 * x * (1 + tanh(c * (x + 0.044715 x^3)))`.
fn gelu_tanh<T: Float>(x: T) -> T {
    let c = T::from_f64(0.797_884_560_802_865_4); // sqrt(2/pi)
    let halff: T = T::from_f64(0.5);
    let one = T::ONE;
    let cube_coef = T::from_f64(0.044_715);
    let tanh_arg = c * (x + cube_coef * x * x * x);
    halff * x * (one + tanh_arg.tanh())
}

// ---------------------------------------------------------------------------
// Matmul
// ---------------------------------------------------------------------------

/// Batched matrix multiplication.
///
/// The trailing two axes of `a` and `b` contract; all leading axes follow the
/// broadcast contract. Because the input layouts are already broadcast, we
/// compute the result shape directly from the two operand shapes.
fn matmul<T: Numeric>(
    a: &[T],
    al: &Layout,
    b: &[T],
    bl: &Layout,
    mul: impl Fn(T, T) -> T,
    add: impl Fn(T, T) -> T,
    zero: T,
) -> Vec<T> {
    let ad = al.shape().dims();
    let bd = bl.shape().dims();

    assert!(ad.len() >= 2 && bd.len() >= 2, "matmul needs rank >= 2");

    let (m, k_a) = (ad[ad.len() - 2], ad[ad.len() - 1]);
    let (k_b, n) = (bd[bd.len() - 2], bd[bd.len() - 1]);
    assert_eq!(k_a, k_b, "inner dimensions must agree");

    // Broadcast batch dims.
    let a_batch = &ad[..ad.len() - 2];
    let b_batch = &bd[..bd.len() - 2];
    let batch = broadcast_batch(a_batch, b_batch);
    let batch_size: usize = batch.iter().product();

    let mut out = vec![zero; batch_size * m * n];
    if out.is_empty() {
        return out;
    }

    // Walk the right-hand matrix by rows so its innermost dimension is
    // contiguous for the usual row-major case. The output starts at zero and
    // each cell still receives products in increasing-k order.
    let a_batch_rank = a_batch.len();
    let b_batch_rank = b_batch.len();
    let batch_rank = batch.len();
    let a_m_stride = al.strides()[a_batch_rank];
    let a_k_stride = al.strides()[a_batch_rank + 1];
    let b_k_stride = bl.strides()[b_batch_rank];
    let b_n_stride = bl.strides()[b_batch_rank + 1];

    for bi in 0..batch_size {
        let batch_coords = unravel(bi, &batch);
        let a_base = batch_base_offset(al, &batch_coords, batch_rank, a_batch_rank);
        let b_base = batch_base_offset(bl, &batch_coords, batch_rank, b_batch_rank);
        let out_base = bi * m * n;

        const TILE: usize = 32;
        for i0 in (0..m).step_by(TILE) {
            for k0 in (0..k_a).step_by(TILE) {
                for j0 in (0..n).step_by(TILE) {
                    for i in i0..i0.saturating_add(TILE).min(m) {
                        let a_row = a_base + i * a_m_stride;
                        let out_row = out_base + i * n;
                        for k in k0..k0.saturating_add(TILE).min(k_a) {
                            let av = a[a_row + k * a_k_stride];
                            let b_row = b_base + k * b_k_stride;
                            for j in j0..j0.saturating_add(TILE).min(n) {
                                let out_idx = out_row + j;
                                out[out_idx] =
                                    add(out[out_idx], mul(av, b[b_row + j * b_n_stride]));
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

/// Compute the base storage offset for one broadcasted batch coordinate.
fn batch_base_offset(
    layout: &Layout,
    batch_coords: &[usize],
    batch_rank: usize,
    operand_batch_rank: usize,
) -> usize {
    let mut offset = layout.offset();
    let leading = batch_rank - operand_batch_rank;
    for axis in 0..operand_batch_rank {
        let dim = layout.shape().dims()[axis];
        let coord = if dim == 1 {
            0
        } else {
            batch_coords[leading + axis]
        };
        offset += coord * layout.strides()[axis];
    }
    offset
}

fn broadcast_batch(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let a_off = rank - a.len();
    let b_off = rank - b.len();
    let mut out = Vec::with_capacity(rank);
    for axis in 0..rank {
        let da = if axis < a_off { 1 } else { a[axis - a_off] };
        let db = if axis < b_off { 1 } else { b[axis - b_off] };
        out.push(da.max(db));
    }
    out
}

// ---------------------------------------------------------------------------
// Index utilities
// ---------------------------------------------------------------------------

/// Decode a row-major linear index into coordinates over `dims`.
fn unravel(mut i: usize, dims: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; dims.len()];
    for axis in (0..dims.len()).rev() {
        let d = dims[axis];
        // Zero-size dims produce zero, mirroring `Layout::offsets`.
        coords[axis] = if d == 0 { 0 } else { i % d };
        i /= d.max(1);
    }
    coords
}

/// Encode coordinates over `dims` into a row-major linear index.
fn ravel(coords: &[usize], dims: &[usize]) -> usize {
    coords
        .iter()
        .zip(dims)
        .fold(0usize, |acc, (&c, &d)| acc * d.max(1) + c)
}

/// Sort and deduplicate requested axes, validated against `rank`.
fn normalize_axes(axes: &[usize], rank: usize) -> Vec<usize> {
    let mut v: Vec<usize> = axes.to_vec();
    v.sort_unstable();
    v.dedup();
    v.retain(|&ax| ax < rank);
    v
}

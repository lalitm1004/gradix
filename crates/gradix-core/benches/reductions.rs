//! Benchmarks for reduction operations on the `CpuSequential` backend.
//!
//! Reductions are a known allocation hot spot: the current implementation
//! allocates coordinate vectors per element. These benchmarks quantify that
//! across sum/prod/amin/amax/mean and different axis selections.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use gradix_core::backend::cpu::CpuSequential;
use gradix_core::backend::traits::{FloatOps, ReductionOps};
use gradix_core::layout::{Layout, Shape};

fn mat(rows: usize, cols: usize) -> Layout {
    Layout::contiguous(Shape::new([rows, cols]).unwrap())
}

fn raw(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

fn bench_sum_axes(c: &mut Criterion) {
    let mut group = c.benchmark_group("reductions/sum");

    for &(rows, cols) in &[(100, 100), (1000, 1000), (100, 10000)] {
        let n = rows * cols;
        // Keep benchmark IDs distinct when different shapes have the same
        // element count (both 1000x1000 and 100x10000 contain 1,000,000).
        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements(n as u64));
        let a = raw(n);
        let l = mat(rows, cols);

        group.bench_with_input(BenchmarkId::new("sum_axis0", &shape), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::sum(&a, &l, &[0])))
        });
        group.bench_with_input(BenchmarkId::new("sum_axis1", &shape), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::sum(&a, &l, &[1])))
        });
        group.bench_with_input(BenchmarkId::new("sum_all", &shape), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::sum(&a, &l, &[0, 1])))
        });
    }
    group.finish();
}

fn bench_reduction_kinds(c: &mut Criterion) {
    let mut group = c.benchmark_group("reductions/kinds");

    let (rows, cols) = (1000, 1000);
    let n = rows * cols;
    group.throughput(Throughput::Elements(n as u64));
    let a = raw(n);
    let l = mat(rows, cols);

    group.bench_with_input(BenchmarkId::new("sum", n), &n, |ben, _| {
        ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::sum(&a, &l, &[0])))
    });
    group.bench_with_input(BenchmarkId::new("prod", n), &n, |ben, _| {
        ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::prod(&a, &l, &[0])))
    });
    group.bench_with_input(BenchmarkId::new("amax", n), &n, |ben, _| {
        ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::amax(&a, &l, &[0])))
    });
    group.bench_with_input(BenchmarkId::new("amin", n), &n, |ben, _| {
        ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::amin(&a, &l, &[0])))
    });
    group.bench_with_input(BenchmarkId::new("mean", n), &n, |ben, _| {
        ben.iter(|| black_box(<CpuSequential as FloatOps<f32>>::mean(&a, &l, &[0])))
    });

    group.finish();
}

fn bench_reduction_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("reductions/rank");

    // Same element count, increasing rank: measure the per-axis overhead of
    // the coordinate decode/encode in `reduce`.
    for dims in &[
        vec![16384usize],
        vec![128, 128],
        vec![16, 16, 64],
        vec![4, 8, 8, 64],
    ] {
        let n: usize = dims.iter().product();
        group.throughput(Throughput::Elements(n as u64));
        let a = raw(n);
        let l = Layout::contiguous(Shape::new(dims.clone()).unwrap());

        group.bench_with_input(
            BenchmarkId::new("sum_all", format!("{dims:?}")),
            &n,
            |ben, _| {
                let axes: Vec<usize> = (0..dims.len()).collect();
                ben.iter(|| black_box(<CpuSequential as ReductionOps<f32>>::sum(&a, &l, &axes)))
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_sum_axes,
    bench_reduction_kinds,
    bench_reduction_rank
);
criterion_main!(benches);

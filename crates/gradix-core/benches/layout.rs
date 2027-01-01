//! Benchmarks for `Layout` offset iteration, the shared hot path underlying
//! every backend operation.
//!
//! `Layout::offsets` does a modulo/divide per element per axis; these
//! benchmarks isolate that cost for contiguous, broadcast, and strided
//! layouts, plus the index-tuple iterator used by generic kernels.
//!
//! All results are passed through [`std::hint::black_box`] so the compiler
//! cannot dead-code-eliminate the offset computation.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use gradix_core::layout::{Layout, Shape};

fn bench_offsets(c: &mut Criterion) {
    let mut group = c.benchmark_group("layout/offsets");

    for &n in &[1_000usize, 100_000, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));

        let contiguous = Layout::contiguous(Shape::new([n]).unwrap());
        group.bench_with_input(BenchmarkId::new("contiguous_1d", n), &n, |ben, _| {
            ben.iter(|| black_box(contiguous.offsets().sum::<usize>()))
        });

        let mat = Layout::contiguous(Shape::new([n, 1]).unwrap());
        group.bench_with_input(BenchmarkId::new("contiguous_2d", n), &n, |ben, _| {
            ben.iter(|| black_box(mat.offsets().sum::<usize>()))
        });

        // A broadcast layout of the same size.
        let scalar = Layout::contiguous(Shape::new([1]).unwrap());
        let broadcast = scalar.broadcast(Shape::new([n]).unwrap()).unwrap();
        group.bench_with_input(BenchmarkId::new("broadcast", n), &n, |ben, _| {
            ben.iter(|| black_box(broadcast.offsets().sum::<usize>()))
        });
    }
    group.finish();
}

fn bench_offsets_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("layout/offsets_by_rank");

    // Same element count, increasing rank: shows the per-axis modulo/divide
    // cost scaling with rank.
    for dims in &[
        vec![262144usize],
        vec![512, 512],
        vec![64, 64, 64],
        vec![16, 16, 16, 64],
    ] {
        let n: usize = dims.iter().product();
        group.throughput(Throughput::Elements(n as u64));
        let l = Layout::contiguous(Shape::new(dims.clone()).unwrap());

        group.bench_with_input(
            BenchmarkId::new("offsets", format!("{dims:?}")),
            &n,
            |ben, _| ben.iter(|| black_box(l.offsets().sum::<usize>())),
        );
    }
    group.finish();
}

fn bench_offsets_strided(c: &mut Criterion) {
    let mut group = c.benchmark_group("layout/offsets_strided");

    for &side in &[100usize, 1000] {
        let n = side * side;
        group.throughput(Throughput::Elements(n as u64));
        let contiguous = Layout::contiguous(Shape::new([side, side]).unwrap());
        let transposed = contiguous.transpose(0, 1).unwrap();

        group.bench_with_input(BenchmarkId::new("contiguous", n), &n, |ben, _| {
            ben.iter(|| black_box(contiguous.offsets().sum::<usize>()))
        });
        group.bench_with_input(BenchmarkId::new("transposed", n), &n, |ben, _| {
            ben.iter(|| black_box(transposed.offsets().sum::<usize>()))
        });
    }
    group.finish();
}

fn bench_indices(c: &mut Criterion) {
    let mut group = c.benchmark_group("layout/indices");

    for &n in &[10_000usize, 100_000] {
        group.throughput(Throughput::Elements(n as u64));
        let l = Layout::contiguous(Shape::new([n]).unwrap());
        group.bench_with_input(BenchmarkId::new("indices_1d", n), &n, |ben, _| {
            ben.iter(|| black_box(l.indices().count()))
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_offsets,
    bench_offsets_rank,
    bench_offsets_strided,
    bench_indices
);
criterion_main!(benches);

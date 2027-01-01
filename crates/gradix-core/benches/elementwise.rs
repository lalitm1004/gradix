//! Benchmarks for elementwise operations on the `CpuSequential` backend.
//!
//! These measure the hot paths identified in the performance analysis: the
//! contiguous vs broadcast vs strided cases, binary vs scalar, and the
//! in-place variants. Each is benchmarked across realistic tensor sizes.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use gradix_core::backend::cpu::CpuSequential;
use gradix_core::backend::traits::{FloatOps, NumericOps, SignedOps};
use gradix_core::layout::{Layout, Shape};

fn contiguous(n: usize) -> Layout {
    Layout::contiguous(Shape::new([n]).unwrap())
}

fn raw<T: Copy>(n: usize, f: impl Fn(usize) -> T) -> Vec<T> {
    (0..n).map(f).collect()
}

fn bench_binary_contiguous(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/binary/contiguous");

    for &n in &[1_000usize, 100_000, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));
        let a = raw(n, |i| i as f32);
        let b = raw(n, |i| (i as f32) * 0.5);
        let l = contiguous(n);

        group.bench_with_input(BenchmarkId::new("add", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::add(&a, &l, &b, &l)))
        });
        group.bench_with_input(BenchmarkId::new("mul", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::mul(&a, &l, &b, &l)))
        });
    }
    group.finish();
}

fn bench_binary_broadcast(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/binary/broadcast");

    for &n in &[1_000usize, 100_000, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));
        // Scalar broadcast against a large vector: a is size 1, b is size n.
        let a = raw(1, |_| 2.0f32);
        let b = raw(n, |i| i as f32);
        let al = contiguous(1);
        let bl = contiguous(n);
        let (al, bl, _) = al.broadcast_pair(&bl).unwrap();

        group.bench_with_input(BenchmarkId::new("add_scalar_broadcast", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::add(&a, &al, &b, &bl)))
        });
    }
    group.finish();
}

fn bench_binary_strided(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/binary/strided");

    for &side in &[100usize, 1000] {
        let n = side * side;
        group.throughput(Throughput::Elements(n as u64));
        // Row-major 2D matrix and its transpose (strided).
        let a = raw(n, |i| i as f32);
        let b = raw(n, |i| (i as f32) + 1.0);
        let al = Layout::contiguous(Shape::new([side, side]).unwrap());
        let bl = al.transpose(0, 1).unwrap();

        group.bench_with_input(BenchmarkId::new("add_transposed", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::add(&a, &al, &b, &bl)))
        });
    }
    group.finish();
}

fn bench_scalar(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/scalar");

    for &n in &[1_000usize, 100_000, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));
        let a = raw(n, |i| i as f32);
        let l = contiguous(n);

        group.bench_with_input(BenchmarkId::new("add_scalar", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::add_scalar(&a, &l, 1.0)))
        });
    }
    group.finish();
}

fn bench_inplace(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/inplace");

    for &n in &[100_000usize, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));
        let b = raw(n, |i| i as f32);

        group.bench_with_input(BenchmarkId::new("add_inplace", n), &n, |ben, _| {
            let mut a = raw(n, |i| i as f32);
            let l = contiguous(n);
            ben.iter(|| {
                <CpuSequential as NumericOps<f32>>::add_inplace(&mut a, &b, &l);
                black_box(())
            })
        });
        group.bench_with_input(BenchmarkId::new("add_scalar_inplace", n), &n, |ben, _| {
            let mut a = raw(n, |i| i as f32);
            ben.iter(|| {
                <CpuSequential as NumericOps<f32>>::add_scalar_inplace(&mut a, 1.0);
                black_box(())
            })
        });
    }
    group.finish();
}

fn bench_unary_math(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise/unary");

    for &n in &[100_000usize, 1_000_000] {
        group.throughput(Throughput::Elements(n as u64));
        let a = raw(n, |i| (i as f32) * 0.001);
        let l = contiguous(n);

        group.bench_with_input(BenchmarkId::new("exp", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as FloatOps<f32>>::exp(&a, &l)))
        });
        group.bench_with_input(BenchmarkId::new("sqrt", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as FloatOps<f32>>::sqrt(&a, &l)))
        });
        group.bench_with_input(BenchmarkId::new("neg", n), &n, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as SignedOps<f32>>::neg(&a, &l)))
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_binary_contiguous,
    bench_binary_broadcast,
    bench_binary_strided,
    bench_scalar,
    bench_inplace,
    bench_unary_math,
);
criterion_main!(benches);

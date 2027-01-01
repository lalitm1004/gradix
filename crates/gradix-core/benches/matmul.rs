//! Benchmarks for matrix multiplication on the `CpuSequential` backend.
//!
//! The current matmul is a naive un-tiled triple loop with per-element
//! allocation. These benchmarks quantify the current cost across square matrix
//! sizes, which is the key target for tiling, SIMD, and allocation removal.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use gradix_core::backend::cpu::CpuSequential;
use gradix_core::backend::traits::NumericOps;
use gradix_core::layout::{Layout, Shape};

fn bench_matmul_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul/square");

    for &side in &[16usize, 32, 64, 128, 256] {
        let n = side * side;
        let a = (0..n).map(|i| (i as f32) * 0.001).collect::<Vec<_>>();
        let b = (0..n).map(|i| (i as f32) * 0.001).collect::<Vec<_>>();
        let al = Layout::contiguous(Shape::new([side, side]).unwrap());
        let bl = Layout::contiguous(Shape::new([side, side]).unwrap());
        // Throughput ~ side^3 floating point ops.
        group.throughput(Throughput::Elements((side * side * side) as u64));

        group.bench_with_input(BenchmarkId::new("f32", side), &side, |ben, _| {
            ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::matmul(&a, &al, &b, &bl)))
        });
    }
    group.finish();
}

fn bench_matmul_rectangular(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul/rectangular");

    for (m, k, n) in [(128usize, 64, 128), (512, 256, 512)] {
        let a = (0..m * k).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
        let al = Layout::contiguous(Shape::new([m, k]).unwrap());
        let b = (0..k * n).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
        let bl = Layout::contiguous(Shape::new([k, n]).unwrap());

        group.throughput(Throughput::Elements((m * k * n) as u64));
        group.bench_with_input(
            BenchmarkId::new("f32", format!("{m}x{k}x{n}")),
            &(m, k, n),
            |ben, _| {
                ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::matmul(&a, &al, &b, &bl)))
            },
        );
    }
    group.finish();
}

fn bench_matmul_batched(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul/batched");

    for (batch, side) in [(8usize, 32), (32, 32)] {
        let a = (0..batch * side * side)
            .map(|i| i as f32 * 0.001)
            .collect::<Vec<_>>();
        let al = Layout::contiguous(Shape::new([batch, side, side]).unwrap());
        let b = (0..batch * side * side)
            .map(|i| i as f32 * 0.001)
            .collect::<Vec<_>>();
        let bl = Layout::contiguous(Shape::new([batch, side, side]).unwrap());

        group.throughput(Throughput::Elements((batch * side * side * side) as u64));
        group.bench_with_input(
            BenchmarkId::new("f32", format!("batch{batch}x{side}")),
            &(batch, side),
            |ben, _| {
                ben.iter(|| black_box(<CpuSequential as NumericOps<f32>>::matmul(&a, &al, &b, &bl)))
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_matmul_square,
    bench_matmul_rectangular,
    bench_matmul_batched
);
criterion_main!(benches);

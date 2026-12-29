// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Latency and throughput of the numerical core. Run with `cargo bench`; add
//! `--features parallel` to include the rayon batch.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use tailsvm::{conformal, risk};

/// Deterministic pseudo-random distributions over five levels, row-major.
fn rows(n: usize) -> Vec<f64> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 + 1e-3
    };
    let mut out = Vec::with_capacity(5 * n);
    for _ in 0..n {
        let w: Vec<f64> = (0..5).map(|_| next()).collect();
        let s: f64 = w.iter().sum();
        out.extend(w.iter().map(|x| x / s));
    }
    out
}

fn single(c: &mut Criterion) {
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let p = &rows(1)[..];
    c.bench_function("lower_cvar one row", |b| {
        b.iter(|| risk::lower_cvar(black_box(&levels), black_box(p), black_box(0.2)))
    });
}

fn batch(c: &mut Criterion) {
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let mut group = c.benchmark_group("lower_cvar batch");
    for n in [1_000usize, 100_000, 1_000_000] {
        let r = rows(n);
        let mut out = vec![0.0; n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("serial", n), &n, |b, _| {
            b.iter(|| risk::lower_cvar_batch(&levels, black_box(&r), 0.2, &mut out).unwrap())
        });
        #[cfg(feature = "parallel")]
        group.bench_with_input(BenchmarkId::new("parallel", n), &n, |b, _| {
            b.iter(|| risk::lower_cvar_batch_par(&levels, black_box(&r), 0.2, &mut out).unwrap())
        });
    }
    group.finish();
}

fn crc(c: &mut Criterion) {
    let n = 10_000usize;
    let r = rows(n);
    let p: Vec<&[f64]> = r.chunks_exact(5).collect();
    let y_rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..5)
                .map(|j| ((i * 7 + j * 3) % 4 == 0) as u8 as f64)
                .collect()
        })
        .collect();
    let y: Vec<&[f64]> = y_rows.iter().map(|v| v.as_slice()).collect();
    let mut group = c.benchmark_group("conformal");
    group.throughput(Throughput::Elements((5 * n) as u64));
    group.bench_function("lambda_hat 50k candidates", |b| {
        b.iter(|| conformal::lambda_hat(black_box(&p), black_box(&y), 0.1).unwrap())
    });
    group.finish();
}

criterion_group!(benches, single, batch, crc);
criterion_main!(benches);

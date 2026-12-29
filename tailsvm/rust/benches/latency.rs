// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Latency distributions, allocations and thread scaling of the numerical core, without
//! criterion, so that percentiles and allocation counts can be reported. Each workload is run
//! to warm up, then timed in samples; a sample times a block of calls sized to take about a
//! millisecond. A counting global allocator records the allocations and bytes of one call.
//! Run with `cargo bench --features parallel --bench latency`; set `TAILSVM_BENCH_QUICK=1` for
//! a shorter run. Output: one Markdown table and, with `TAILSVM_BENCH_JSON=<path>`, JSON.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tailsvm::{conformal, rankers, risk};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size(), Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n, Ordering::Relaxed);
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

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

struct Stats {
    median: f64,
    median_lo: f64,
    median_hi: f64,
    p95: f64,
    p99: f64,
    min: f64,
    samples: usize,
    block: usize,
    allocs: usize,
    bytes: usize,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    // linear interpolation between order statistics, as Python's "inclusive" method
    let h = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

fn measure(mut f: impl FnMut(), warmup: usize, samples: usize) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    let t = Instant::now();
    f();
    let once = t.elapsed().as_secs_f64().max(1e-9);
    let (allocs, bytes) = (
        ALLOCS.load(Ordering::Relaxed) - a0,
        BYTES.load(Ordering::Relaxed) - b0,
    );
    let block = ((1e-3 / once) as usize).max(1);
    let mut times: Vec<f64> = (0..samples)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..block {
                f();
            }
            t.elapsed().as_secs_f64() / block as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    // distribution-free 95% interval for the median from order statistics (normal
    // approximation to the binomial), valid for independent samples
    let k = ((samples as f64) / 2.0 - 1.96 * (samples as f64).sqrt() / 2.0).max(0.0) as usize;
    Stats {
        median: quantile(&times, 0.5),
        median_lo: times[k],
        median_hi: times[samples - 1 - k],
        p95: quantile(&times, 0.95),
        p99: quantile(&times, 0.99),
        min: times[0],
        samples,
        block,
        allocs,
        bytes,
    }
}

fn fmt(s: f64) -> String {
    for (unit, scale) in [("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)] {
        if s >= scale {
            return format!("{:.3} {unit}", s / scale);
        }
    }
    format!("{:.3} ns", s * 1e9)
}

fn main() {
    let quick = std::env::var_os("TAILSVM_BENCH_QUICK").is_some();
    let (warmup, samples) = if quick { (3, 30) } else { (10, 200) };
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let mut records: Vec<(String, usize, usize, Stats)> = Vec::new();
    let mut run = |name: &str, size: usize, threads: usize, f: &mut dyn FnMut()| {
        let s = measure(f, warmup, samples);
        println!(
            "| {name} | {threads} | {} ({} to {}) | {} | {} | {} | {} B |",
            fmt(s.median),
            fmt(s.median_lo),
            fmt(s.median_hi),
            fmt(s.p95),
            fmt(s.p99),
            s.allocs,
            s.bytes
        );
        records.push((name.to_string(), size, threads, s));
    };
    println!(
        "| workload | threads | median (95% interval) | p95 | p99 | allocations | bytes allocated |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- |");

    let one = rows(1);
    run("lower_cvar, 1 distribution", 1, 1, &mut || {
        black_box(risk::lower_cvar(black_box(&levels), black_box(&one), 0.2).unwrap());
    });
    run("cvar_rounding_bound, 5 levels", 1, 1, &mut || {
        black_box(risk::cvar_rounding_bound(black_box(&levels), 0.2).unwrap());
    });
    let sizes: &[usize] = if quick {
        &[1_000, 100_000]
    } else {
        &[1_000, 100_000, 1_000_000]
    };
    for &n in sizes {
        let r = rows(n);
        let mut out = vec![0.0; n];
        let name = format!("lower_cvar_batch, {n} distributions");
        run(&name, n, 1, &mut || {
            risk::lower_cvar_batch(&levels, black_box(&r), 0.2, &mut out).unwrap();
        });
        #[cfg(feature = "parallel")]
        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let name = format!("lower_cvar_batch_par, {n} distributions");
            run(&name, n, threads, &mut || {
                pool.install(|| {
                    risk::lower_cvar_batch_par(&levels, black_box(&r), 0.2, &mut out).unwrap()
                });
            });
        }
    }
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
    run(
        "conformal threshold, 10000 users, 50000 candidates",
        n,
        1,
        &mut || {
            black_box(conformal::threshold(black_box(&p), black_box(&y), 0.1).unwrap());
        },
    );
    let d = rows(100_000);
    let dist: Vec<Vec<f64>> = d.chunks_exact(5).map(|c| c.to_vec()).collect();
    run("cvar_scores, 100000 items", 100_000, 1, &mut || {
        black_box(rankers::cvar_scores(&levels, black_box(&dist), 0.2).unwrap());
    });
    // rows drawn from 50 distinct distributions with probabilities k / 64: many exact ties
    let distinct: Vec<Vec<f64>> = rows(50)
        .chunks_exact(5)
        .map(|c| {
            let w: Vec<f64> = c.iter().map(|x| (x * 64.0).ceil()).collect();
            let s: f64 = w.iter().sum();
            w.iter().map(|x| x / s).collect()
        })
        .collect();
    let tied_sizes: &[usize] = if quick { &[2_000] } else { &[2_000, 20_000] };
    for &m in tied_sizes {
        let tied: Vec<Vec<f64>> = (0..m).map(|i| distinct[(i * 31) % 50].clone()).collect();
        let name = format!("cvar_scores, {m} rows of 50 distinct distributions");
        run(&name, m, 1, &mut || {
            black_box(rankers::cvar_scores(&levels, black_box(&tied), 0.2).unwrap());
        });
    }
    run(
        "lower_cvar_correctly_rounded, 1 distribution",
        1,
        1,
        &mut || {
            black_box(
                risk::lower_cvar_correctly_rounded(black_box(&levels), black_box(&one), 0.2)
                    .unwrap(),
            );
        },
    );
    let keys: Vec<f64> = rows(20_000).iter().map(|x| x * 10.0).collect();
    let second: Vec<f64> = keys.iter().rev().copied().collect();
    run("lexicographic, 100000 keys", 100_000, 1, &mut || {
        black_box(rankers::lexicographic(black_box(&keys), black_box(&second)).unwrap());
    });
    run(
        "lexicographic_tol, tol 0.01, 100000 keys",
        100_000,
        1,
        &mut || {
            black_box(
                rankers::lexicographic_tol(black_box(&keys), black_box(&second), 0.01).unwrap(),
            );
        },
    );

    if let Some(path) = std::env::var_os("TAILSVM_BENCH_JSON") {
        let body: Vec<String> = records
            .iter()
            .map(|(name, size, threads, s)| {
                format!(
                    "  {{\"workload\": \"{name}\", \"size\": {size}, \"threads\": {threads}, \
                     \"median_s\": {:e}, \"median_ci95_s\": [{:e}, {:e}], \"p95_s\": {:e}, \"p99_s\": {:e}, \"min_s\": {:e}, \
                     \"samples\": {}, \"calls_per_sample\": {}, \"allocations\": {}, \
                     \"bytes_allocated\": {}}}",
                    s.median, s.median_lo, s.median_hi, s.p95, s.p99, s.min, s.samples, s.block, s.allocs, s.bytes
                )
            })
            .collect();
        let json = format!(
            "{{\"warmup\": {warmup}, \"results\": [\n{}\n]}}\n",
            body.join(",\n")
        );
        std::fs::write(path, json).unwrap();
    }
}

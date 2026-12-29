// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Order-of-magnitude performance gates, run in release mode by CI with
//! `cargo test --release --test performance -- --ignored`. The bounds are about thirty times
//! the times in BENCHMARKS.md, so they hold on slow shared machines and fail only when a change
//! makes a hot path structurally slower, such as an allocation per row.

use std::time::Instant;
use tailsvm::risk;

fn best_of<F: FnMut()>(mut f: F) -> f64 {
    (0..5)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn rows(n: usize) -> Vec<f64> {
    // a fixed linear congruential sequence, so the gate needs no random-number crate
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut out = Vec::with_capacity(5 * n);
    for _ in 0..n {
        let mut w = [0.0; 5];
        for x in &mut w {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *x = (state >> 11) as f64 / (1u64 << 53) as f64 + 1e-3;
        }
        let s: f64 = w.iter().sum();
        out.extend(w.iter().map(|x| x / s));
    }
    out
}

#[test]
#[ignore = "timing gate, run in release mode"]
fn cvar_of_one_distribution() {
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let p = &rows(1)[..];
    let t = best_of(|| {
        for _ in 0..100_000 {
            std::hint::black_box(risk::lower_cvar(&levels, std::hint::black_box(p), 0.2).unwrap());
        }
    });
    assert!(
        t / 100_000.0 < 0.5e-6,
        "{} ns per call",
        t / 100_000.0 * 1e9
    );
}

#[test]
#[ignore = "timing gate, run in release mode"]
fn cvar_of_a_hundred_thousand_distributions() {
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let batch = rows(100_000);
    let mut out = vec![0.0; 100_000];
    let t = best_of(|| risk::lower_cvar_batch(&levels, &batch, 0.2, &mut out).unwrap());
    assert!(t < 0.05, "{t} s");
}

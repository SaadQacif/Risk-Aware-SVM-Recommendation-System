// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Arbitrary candidate sets and targets: no panic, and an Ok threshold meets its condition.
#![no_main]
use libfuzzer_sys::fuzz_target;
use tailsvm::conformal;

fuzz_target!(|data: (Vec<Vec<(f64, bool)>>, f64)| {
    let (users, eps) = data;
    let p_rows: Vec<Vec<f64>> = users
        .iter()
        .map(|u| u.iter().map(|x| x.0).collect())
        .collect();
    let y_rows: Vec<Vec<f64>> = users
        .iter()
        .map(|u| u.iter().map(|x| x.1 as u8 as f64).collect())
        .collect();
    let p: Vec<&[f64]> = p_rows.iter().map(|v| v.as_slice()).collect();
    let y: Vec<&[f64]> = y_rows.iter().map(|v| v.as_slice()).collect();
    if let Ok(lam) = conformal::lambda_hat(&p, &y, eps) {
        assert!((0.0..=1.0).contains(&lam));
        let loss = conformal::exposure(&p, &y, lam).unwrap();
        let n = loss.len() as f64;
        let mean = loss.iter().sum::<f64>() / n;
        assert!(lam == 1.0 || n / (n + 1.0) * mean + 1.0 / (n + 1.0) <= eps + 1e-12);
    }
});

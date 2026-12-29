// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Arbitrary input must never panic. The input is also shaped into a valid distribution, so
//! that the invariants of every Ok value are exercised and not only the input checks.
#![no_main]
use libfuzzer_sys::fuzz_target;
use tailsvm::risk;

fuzz_target!(|data: (Vec<f64>, Vec<f64>, f64)| {
    let (raw_levels, raw_p, raw_alpha) = data;
    let _ = risk::lower_cvar(&raw_levels, &raw_p, raw_alpha);
    let _ = risk::lower_cvar_variational(&raw_levels, &raw_p, raw_alpha);
    let _ = risk::wasserstein1(&raw_levels, &raw_p, &raw_p);

    let mut levels: Vec<f64> = raw_levels
        .iter()
        .copied()
        .filter(|v| v.is_finite() && v.abs() < 1e12)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let mut p: Vec<f64> = raw_p
        .iter()
        .take(levels.len())
        .map(|x| {
            if x.is_finite() {
                x.abs().min(1e12)
            } else {
                0.0
            }
        })
        .collect();
    levels.truncate(p.len());
    let total: f64 = p.iter().sum();
    if levels.is_empty() || !(total > 0.0) {
        return;
    }
    p.iter_mut().for_each(|x| *x /= total);
    let alpha = if raw_alpha.is_finite() {
        raw_alpha.abs().fract().max(1e-300)
    } else {
        0.5
    };
    if let (Ok(c), Ok(v), Ok(m)) = (
        risk::lower_cvar(&levels, &p, alpha),
        risk::lower_cvar_variational(&levels, &p, alpha),
        risk::mean(&levels, &p),
    ) {
        let (lo, hi) = (levels[0], levels[levels.len() - 1]);
        // both forms are within their proven bounds (1 and 2 times `bound`) of the exact value
        let bound = risk::cvar_rounding_bound(&levels, alpha).unwrap();
        assert!(
            lo <= c && c <= hi && lo <= m && m <= hi,
            "a summary left the support"
        );
        assert!(
            (c - v).abs() <= 3.0 * bound,
            "forms disagree: {c} vs {v}, bound {bound}"
        );
        // exact CVaR <= exact mean; the mean's own rounding is at most 2K u max |v|
        let k = levels.len() as f64;
        let tol = bound + 2.0 * k * f64::EPSILON * lo.abs().max(hi.abs());
        assert!(c <= m + tol, "CVaR {c} above the mean {m}");
    }
});

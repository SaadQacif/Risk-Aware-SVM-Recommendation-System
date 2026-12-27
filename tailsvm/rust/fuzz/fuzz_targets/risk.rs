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
        .map(|x| if x.is_finite() { x.abs().min(1e12) } else { 0.0 })
        .collect();
    levels.truncate(p.len());
    let total: f64 = p.iter().sum();
    if levels.is_empty() || !(total > 0.0) {
        return;
    }
    p.iter_mut().for_each(|x| *x /= total);
    let alpha = if raw_alpha.is_finite() { raw_alpha.abs().fract().max(1e-300) } else { 0.5 };
    if let (Ok(c), Ok(v), Ok(m)) = (
        risk::lower_cvar(&levels, &p, alpha),
        risk::lower_cvar_variational(&levels, &p, alpha),
        risk::mean(&levels, &p),
    ) {
        let (lo, hi) = (levels[0], levels[levels.len() - 1]);
        let tol = 1e-6 * (1.0 + lo.abs().max(hi.abs()));
        assert!(c >= lo - tol && c <= hi + tol, "CVaR {c} outside [{lo}, {hi}]");
        assert!((c - v).abs() <= tol, "forms disagree: {c} vs {v}");
        assert!(c <= m + tol, "CVaR {c} above the mean {m}");
    }
});

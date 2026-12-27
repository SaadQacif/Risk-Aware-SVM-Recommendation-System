//! Exact conformal risk control for recommendation sets.
//!
//! At strictness `lambda` a user keeps the candidates with `1 - p > lambda`; the loss is the
//! number of kept disliked candidates divided by the number of candidates. The rule
//! `lambda_hat = inf { lambda : n/(n+1) * mean loss + 1/(n+1) <= epsilon }` gives
//! `E[loss of a new user at lambda_hat] <= epsilon` for exchangeable users. The mean loss is a
//! step function that jumps only at `1 - p` of disliked candidates, so the infimum is attained
//! at 0 or at one of those values.

use crate::Error;

fn check(p_bad: &[&[f64]], y_bad: &[&[f64]]) -> Result<(), Error> {
    if p_bad.len() != y_bad.len() || p_bad.is_empty() {
        return Err(Error::Candidates);
    }
    for (p, y) in p_bad.iter().zip(y_bad) {
        if p.is_empty()
            || p.len() != y.len()
            || p.iter().any(|&x| !(0.0..=1.0).contains(&x))
            || y.iter().any(|&x| x != 0.0 && x != 1.0)
        {
            return Err(Error::Candidates);
        }
    }
    Ok(())
}

/// Loss of every user at strictness `lambda`.
pub fn exposure(p_bad: &[&[f64]], y_bad: &[&[f64]], lambda: f64) -> Result<Vec<f64>, Error> {
    check(p_bad, y_bad)?;
    Ok(p_bad
        .iter()
        .zip(y_bad)
        .map(|(p, y)| {
            let hit: f64 = p
                .iter()
                .zip(y.iter())
                .filter(|(q, _)| 1.0 - **q > lambda)
                .map(|(_, v)| v)
                .sum();
            hit / p.len() as f64
        })
        .collect())
}

/// The exact conformal threshold `lambda_hat` with loss bound 1.
pub fn lambda_hat(p_bad: &[&[f64]], y_bad: &[&[f64]], epsilon: f64) -> Result<f64, Error> {
    check(p_bad, y_bad)?;
    if !(epsilon > 0.0 && epsilon < 1.0) {
        return Err(Error::Epsilon);
    }
    let n = p_bad.len() as f64;
    let mut breaks: Vec<(f64, f64)> = Vec::new();
    for (p, y) in p_bad.iter().zip(y_bad) {
        let w = 1.0 / (n * p.len() as f64);
        for (q, v) in p.iter().zip(y.iter()) {
            if *v > 0.0 {
                breaks.push((1.0 - q, w));
            }
        }
    }
    breaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut candidates: Vec<f64> = std::iter::once(0.0)
        .chain(breaks.iter().map(|b| b.0))
        .chain(std::iter::once(1.0))
        .collect();
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();
    // suffix sums of weights; the risk at lambda counts breakpoints strictly above lambda
    let mut above = vec![0.0; breaks.len() + 1];
    for k in (0..breaks.len()).rev() {
        above[k] = above[k + 1] + breaks[k].1;
    }
    for lam in candidates {
        let first_above = breaks.partition_point(|b| b.0 <= lam);
        let risk = above[first_above];
        if n / (n + 1.0) * risk + 1.0 / (n + 1.0) <= epsilon {
            return Ok(lam);
        }
    }
    Ok(1.0)
}

/// `min(r0, epsilon - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean
/// loss `r0` of recommending every candidate over all `n + 1` users, before the expectation.
pub fn risk_floor(r0: f64, n: usize, epsilon: f64) -> f64 {
    r0.min(epsilon - 2.0 / (n as f64 + 1.0))
}

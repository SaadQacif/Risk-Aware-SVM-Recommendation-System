// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Exact conformal risk control for recommendation sets.
//!
//! At strictness `lambda` a user keeps the candidates with score `1 - p > lambda`, the score
//! computed once in IEEE double arithmetic; the loss is the number of kept disliked candidates
//! divided by the number of candidates. The rule
//! `lambda_hat = inf { lambda : n/(n+1) * mean loss + 1/(n+1) <= epsilon }` gives
//! `E[loss of a new user at lambda_hat] <= epsilon` for exchangeable users. The mean loss is a
//! step function that jumps only at the scores of disliked candidates, so the infimum is
//! attained at 0 or at one of those values.
//!
//! The condition is decided in exact rational arithmetic (docs/theory.md, Proposition 20): with
//! `C_m` the number of disliked candidates above `lambda` among users with `m` candidates, it
//! reads `sum_m C_m / m + 1 <= epsilon (n + 1)`, with `epsilon` taken at its exact value. A
//! float pass locates the threshold and the exact test confirms it, or a binary search with the
//! exact test replaces it. The result is the same as the Python and Julia implementations'.

use crate::Error;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use std::collections::BTreeMap;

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

fn check_lambda(lambda: f64) -> Result<(), Error> {
    if (0.0..=1.0).contains(&lambda) {
        Ok(())
    } else {
        Err(Error::Argument)
    }
}

/// Loss of every user at strictness `lambda` in `[0, 1]`.
pub fn exposure(p_bad: &[&[f64]], y_bad: &[&[f64]], lambda: f64) -> Result<Vec<f64>, Error> {
    check(p_bad, y_bad)?;
    check_lambda(lambda)?;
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

/// Which candidates of one user are kept at strictness `lambda`: `out[j] = 1 - p[j] > lambda`.
/// Every probability must lie in `[0, 1]`, so an invalid input is never kept.
pub fn keep(p: &[f64], lambda: f64, out: &mut [bool]) -> Result<(), Error> {
    check_lambda(lambda)?;
    if p.len() != out.len() {
        return Err(Error::Length);
    }
    if p.iter().any(|&x| !(0.0..=1.0).contains(&x)) {
        return Err(Error::Candidates);
    }
    for (o, q) in out.iter_mut().zip(p) {
        *o = 1.0 - q > lambda;
    }
    Ok(())
}

/// The fitted threshold and whether any strictness in `[0, 1]` meets the target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Threshold {
    /// The strictness `lambda_hat`; 1 when the target cannot be met.
    pub lambda: f64,
    /// Whether some strictness meets the target, which holds exactly when
    /// `epsilon >= 1/(n+1)`.
    pub feasible: bool,
    /// Whether the float pass missed the exact threshold and the exact search replaced it.
    pub exact_fallback: bool,
}

struct Breaks {
    score: Vec<f64>,
    size: Vec<usize>,
}

impl Breaks {
    /// `sum_m C_m / m + 1 <= epsilon (n + 1)` exactly, for the scores strictly above `lambda`.
    fn meets(&self, lambda: f64, n: usize, epsilon: &BigRational) -> bool {
        let first = self.score.partition_point(|&s| s <= lambda);
        let mut counts: BTreeMap<usize, u64> = BTreeMap::new();
        for &m in &self.size[first..] {
            *counts.entry(m).or_insert(0) += 1;
        }
        let mut lhs = BigRational::one();
        for (m, c) in counts {
            lhs += BigRational::new(BigInt::from(c), BigInt::from(m));
        }
        lhs <= epsilon * BigRational::from_integer(BigInt::from(n + 1))
    }
}

/// The exact conformal threshold with loss bound 1, and whether the target is feasible.
pub fn threshold(p_bad: &[&[f64]], y_bad: &[&[f64]], epsilon: f64) -> Result<Threshold, Error> {
    check(p_bad, y_bad)?;
    if !(epsilon > 0.0 && epsilon < 1.0) {
        return Err(Error::Epsilon);
    }
    let n = p_bad.len();
    let nf = n as f64;
    let mut pairs: Vec<(f64, usize)> = Vec::new();
    for (p, y) in p_bad.iter().zip(y_bad) {
        for (q, v) in p.iter().zip(y.iter()) {
            if *v > 0.0 {
                pairs.push((1.0 - q, p.len()));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let breaks = Breaks {
        score: pairs.iter().map(|b| b.0).collect(),
        size: pairs.iter().map(|b| b.1).collect(),
    };
    let mut candidates: Vec<f64> = std::iter::once(0.0)
        .chain(breaks.score.iter().copied())
        .chain(std::iter::once(1.0))
        .collect();
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();
    // float pass: suffix sums of the weights 1/(n m), in the same order as the Python code
    let mut above = vec![0.0; pairs.len() + 1];
    for k in (0..pairs.len()).rev() {
        above[k] = above[k + 1] + 1.0 / (nf * breaks.size[k] as f64);
    }
    let float_ok = |lam: f64| {
        let risk = above[breaks.score.partition_point(|&s| s <= lam)];
        nf / (nf + 1.0) * risk + 1.0 / (nf + 1.0) <= epsilon
    };
    let eps = BigRational::from_float(epsilon).ok_or(Error::Epsilon)?;
    let meets = |i: usize| breaks.meets(candidates[i], n, &eps);
    let mut i = candidates
        .iter()
        .position(|&c| float_ok(c))
        .unwrap_or(candidates.len());
    let confirmed = (i == candidates.len() || meets(i)) && (i == 0 || !meets(i - 1));
    if !confirmed {
        let (mut lo, mut hi) = (0, candidates.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if meets(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        i = lo;
    }
    let feasible = i < candidates.len();
    Ok(Threshold {
        lambda: if feasible { candidates[i] } else { 1.0 },
        feasible,
        exact_fallback: !confirmed,
    })
}

/// The exact conformal threshold `lambda_hat` with loss bound 1 (1 when infeasible).
pub fn lambda_hat(p_bad: &[&[f64]], y_bad: &[&[f64]], epsilon: f64) -> Result<f64, Error> {
    threshold(p_bad, y_bad, epsilon).map(|t| t.lambda)
}

/// `r0` when it is at most `epsilon - 2/(n+1)`, and otherwise that difference, formed exactly and
/// then rounded once by `round`.
fn rounded_floor(
    r0: f64,
    n: usize,
    epsilon: f64,
    round: fn(&BigRational) -> f64,
) -> Result<f64, Error> {
    if n == 0 || !(0.0..=1.0).contains(&r0) {
        return Err(Error::Argument);
    }
    if !(epsilon > 0.0 && epsilon < 1.0) {
        return Err(Error::Epsilon);
    }
    let q = |x: f64| BigRational::from_float(x).expect("finite");
    let floor = q(epsilon) - BigRational::new(BigInt::from(2u8), BigInt::from(n) + BigInt::one());
    Ok(if q(r0) <= floor { r0 } else { round(&floor) })
}

/// `min(r0, epsilon - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean
/// loss `r0` in `[0, 1]` at strictness 0 over all `n + 1` users, before the expectation;
/// `n >= 1` and `epsilon` in `(0, 1)`. At strictness 0 a candidate with dislike probability 1 is
/// not kept, so `r0` is the mean of [`exposure`] at 0 and not the mean loss of recommending
/// every candidate.
///
/// Correctly rounded for every `n`: the nearest float, which can lie above the exact bound by
/// half a unit in the last place. [`risk_floor_certified`] rounds down instead.
pub fn risk_floor(r0: f64, n: usize, epsilon: f64) -> Result<f64, Error> {
    rounded_floor(r0, n, epsilon, crate::risk::nearest)
}

/// The bound of [`risk_floor`] as the largest float not above its exact value, so that the
/// returned number is itself a lower bound for the given `r0` and `epsilon`.
pub fn risk_floor_certified(r0: f64, n: usize, epsilon: f64) -> Result<f64, Error> {
    rounded_floor(r0, n, epsilon, crate::risk::float_down)
}

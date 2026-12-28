//! Risk summaries of a discrete distribution over ordered levels.
//!
//! A row `q` is accepted when every entry is finite and at least `-ATOL` and the row sums to 1
//! within `ATOL`; it stands for `p* = max(q, 0) / sum(max(q, 0))`, and every function evaluates
//! `p*`. Results are returned in their exact range. [`lower_cvar`] computes
//! `CVaR = v_K - sum_{j<K} d_j min(F_j / alpha, 1)`, whose terms are all non-negative, and is
//! within [`cvar_rounding_bound`] of the exact CVaR of `p*` (docs/theory.md, Theorem 19).

use crate::Error;

/// Tolerance for a probability vector's sum and for negative rounding error.
pub const ATOL: f64 = 1e-9;
const U: f64 = f64::EPSILON / 2.0; // 2^-53
const ETA: f64 = f64::from_bits(1); // 2^-1074, the smallest positive subnormal

/// Validates a row and returns the sum of its clipped entries, the normaliser of `p*`.
fn check(levels: &[f64], p: &[f64]) -> Result<f64, Error> {
    check_levels(levels)?;
    let sum: f64 = p.iter().sum();
    if p.len() != levels.len()
        || p.iter().any(|&x| !x.is_finite() || x < -ATOL)
        || (sum - 1.0).abs() > ATOL
    {
        return Err(Error::Probabilities);
    }
    Ok(p.iter().map(|q| q.max(0.0)).sum())
}

fn check_levels(levels: &[f64]) -> Result<(), Error> {
    if levels.is_empty()
        || levels.iter().any(|v| !v.is_finite())
        || levels.windows(2).any(|w| w[1] <= w[0])
        || levels[levels.len() - 1] - levels[0] > f64::MAX / 2.0
    // finite levels: never NaN
    {
        return Err(Error::Levels);
    }
    Ok(())
}

fn check_alpha(alpha: f64) -> Result<(), Error> {
    if alpha > 0.0 && alpha <= 1.0 {
        Ok(())
    } else {
        Err(Error::Alpha)
    }
}

fn clamp_to_levels(x: f64, levels: &[f64]) -> f64 {
    x.max(levels[0]).min(levels[levels.len() - 1])
}

/// `E[X]`, in `[v_1, v_K]`.
pub fn mean(levels: &[f64], p: &[f64]) -> Result<f64, Error> {
    let s = check(levels, p)?;
    let m: f64 = levels
        .iter()
        .zip(p)
        .map(|(v, q)| v * (q.max(0.0) / s))
        .sum();
    Ok(clamp_to_levels(m, levels))
}

/// `P(X <= t)`, in `[0, 1]`. `t` may be infinite but not NaN.
pub fn prob_at_most(levels: &[f64], p: &[f64], t: f64) -> Result<f64, Error> {
    let s = check(levels, p)?;
    if t.is_nan() {
        return Err(Error::Argument);
    }
    let total: f64 = levels
        .iter()
        .zip(p)
        .filter(|(v, _)| **v <= t)
        .map(|(_, q)| q.max(0.0) / s)
        .sum();
    Ok(total.clamp(0.0, 1.0))
}

fn cvar_unchecked(levels: &[f64], p: &[f64], s: f64, alpha: f64) -> f64 {
    let k = levels.len();
    let (mut cdf, mut short) = (0.0, 0.0);
    for j in 0..k - 1 {
        cdf += p[j].max(0.0) / s;
        short += (levels[j + 1] - levels[j]) * (cdf / alpha).min(1.0);
    }
    clamp_to_levels(levels[k - 1] - short, levels)
}

/// Lower-tail `CVaR_alpha` by `v_K - sum_j d_j min(F_j / alpha, 1)`, within
/// [`cvar_rounding_bound`] of the exact value.
pub fn lower_cvar(levels: &[f64], p: &[f64], alpha: f64) -> Result<f64, Error> {
    let s = check(levels, p)?;
    check_alpha(alpha)?;
    Ok(cvar_unchecked(levels, p, s, alpha))
}

/// Lower-tail `CVaR_alpha` by the variational form: the maximum over `k` of
/// `v_k - sum_{j<k} d_j F_j / alpha`, a sum of non-negative terms. An independent check of
/// [`lower_cvar`], within twice its rounding bound of the exact value.
pub fn lower_cvar_variational(levels: &[f64], p: &[f64], alpha: f64) -> Result<f64, Error> {
    let s = check(levels, p)?;
    check_alpha(alpha)?;
    let (mut cdf, mut g, mut best) = (0.0, 0.0, levels[0]);
    for j in 0..levels.len() - 1 {
        cdf += p[j].max(0.0) / s;
        g += (cdf / alpha) * (levels[j + 1] - levels[j]);
        best = best.max(levels[j + 1] - g);
    }
    Ok(clamp_to_levels(best, levels))
}

/// Upper bound on `|lower_cvar(levels, p, alpha) - CVaR_alpha(p*)|` for every accepted row:
/// `gamma_{3K} (v_K - v_1) + u max(|v_1|, |v_K|) + 3 K eta (1 + (v_K - v_1) / alpha)`, rounded
/// upwards (docs/theory.md, Theorem 19). Two CVaRs on the same levels that differ by more than
/// twice this bound are in the order of the exact CVaRs of their rows.
pub fn cvar_rounding_bound(levels: &[f64], alpha: f64) -> Result<f64, Error> {
    check_levels(levels)?;
    check_alpha(alpha)?;
    let k = levels.len() as f64;
    let spread = levels[levels.len() - 1] - levels[0];
    let gamma = 3.0 * k * U / (1.0 - 3.0 * k * U);
    let big = levels[0].abs().max(levels[levels.len() - 1].abs());
    // eta / alpha <= 1 and spread * 3K is never formed, so no intermediate overflows
    let tail = 3.0 * k * ETA + (3.0 * k) * (spread * (ETA / alpha));
    let mut total = (gamma * spread + U * big) + tail;
    for _ in 0..8 {
        total = next_up(total);
    }
    Ok(total)
}

fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return ETA;
    }
    let bits = x.to_bits();
    f64::from_bits(if x > 0.0 { bits + 1 } else { bits - 1 })
}

/// Wasserstein-1 distance `sum_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`, in `[0, v_K - v_1]`.
pub fn wasserstein1(levels: &[f64], p: &[f64], q: &[f64]) -> Result<f64, Error> {
    let sp = check(levels, p)?;
    let sq = check(levels, q)?;
    let (mut fp, mut fq, mut total) = (0.0, 0.0, 0.0);
    for j in 0..levels.len() - 1 {
        fp += p[j].max(0.0) / sp;
        fq += q[j].max(0.0) / sq;
        total += (levels[j + 1] - levels[j]) * (fp - fq).abs();
    }
    Ok(total.clamp(0.0, levels[levels.len() - 1] - levels[0]))
}

/// Gap in true `CVaR_alpha` above which predictions within W1 distance `error` of the truth are
/// guaranteed to order two items correctly: `2 * error / alpha` (sufficient, not necessary).
/// `error` must be non-negative and not NaN.
pub fn cvar_order_gap(error: f64, alpha: f64) -> Result<f64, Error> {
    check_alpha(alpha)?;
    if error.is_nan() || error < 0.0 {
        return Err(Error::Argument);
    }
    Ok(2.0 * error / alpha)
}

fn check_batch(levels: &[f64], rows: &[f64], alpha: f64, out: &[f64]) -> Result<(), Error> {
    check_levels(levels)?;
    check_alpha(alpha)?;
    let k = levels.len();
    if !rows.len().is_multiple_of(k) || rows.len() / k != out.len() {
        return Err(Error::Length);
    }
    Ok(())
}

/// Lower-tail `CVaR_alpha` of each row of `rows`, a row-major `n x K` slice with `K` the number
/// of levels, written into `out` (length `n`). Allocates nothing. If a row is invalid, the
/// error is returned and `out` holds the values of the rows before it.
pub fn lower_cvar_batch(
    levels: &[f64],
    rows: &[f64],
    alpha: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    check_batch(levels, rows, alpha, out)?;
    for (p, o) in rows.chunks_exact(levels.len()).zip(out.iter_mut()) {
        let s = check(levels, p)?;
        *o = cvar_unchecked(levels, p, s, alpha);
    }
    Ok(())
}

/// [`lower_cvar_batch`] split across threads with rayon. The result is bit-for-bit the same as
/// the serial one, since every row is computed by the same sequence of operations.
#[cfg(feature = "parallel")]
pub fn lower_cvar_batch_par(
    levels: &[f64],
    rows: &[f64],
    alpha: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    use rayon::prelude::*;
    check_batch(levels, rows, alpha, out)?;
    const CHUNK: usize = 4096;
    let k = levels.len();
    rows.par_chunks(CHUNK * k)
        .zip(out.par_chunks_mut(CHUNK))
        .try_for_each(|(r, o)| lower_cvar_batch(levels, r, alpha, o))
}

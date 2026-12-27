//! Risk summaries of a discrete distribution over ordered levels.

use crate::Error;

/// Tolerance for a probability vector's sum and for negative rounding error.
pub const ATOL: f64 = 1e-9;

fn check(levels: &[f64], p: &[f64]) -> Result<(), Error> {
    check_levels(levels)?;
    let sum: f64 = p.iter().sum();
    if p.len() != levels.len()
        || p.iter().any(|&x| !x.is_finite() || x < -ATOL)
        || (sum - 1.0).abs() > ATOL
    {
        return Err(Error::Probabilities);
    }
    Ok(())
}

fn check_levels(levels: &[f64]) -> Result<(), Error> {
    if levels.is_empty()
        || levels.iter().any(|v| !v.is_finite())
        || levels.windows(2).any(|w| w[1] <= w[0])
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

/// `E[X]`.
pub fn mean(levels: &[f64], p: &[f64]) -> Result<f64, Error> {
    check(levels, p)?;
    Ok(levels.iter().zip(p).map(|(v, q)| v * q.max(0.0)).sum())
}

/// `P(X <= t)`.
pub fn prob_at_most(levels: &[f64], p: &[f64], t: f64) -> Result<f64, Error> {
    check(levels, p)?;
    Ok(levels
        .iter()
        .zip(p)
        .filter(|(v, _)| **v <= t)
        .map(|(_, q)| q.max(0.0))
        .sum())
}

/// Lower-tail `CVaR_alpha` by the closed form (A).
pub fn lower_cvar(levels: &[f64], p: &[f64], alpha: f64) -> Result<f64, Error> {
    check(levels, p)?;
    check_alpha(alpha)?;
    let mut before = 0.0;
    let mut total = 0.0;
    for (v, &q) in levels.iter().zip(p) {
        let q = q.max(0.0);
        // weights formed after dividing by alpha, so a tiny alpha neither underflows nor cancels
        total += v * (q / alpha).min((1.0 - before / alpha).max(0.0));
        before += q;
    }
    Ok(total)
}

/// Lower-tail `CVaR_alpha` by the variational form (C): the concave, piecewise linear objective
/// `c - E[(c - X)^+]/alpha` is maximised at one of the levels.
pub fn lower_cvar_variational(levels: &[f64], p: &[f64], alpha: f64) -> Result<f64, Error> {
    check(levels, p)?;
    check_alpha(alpha)?;
    let value = |c: f64| {
        let shortfall: f64 = levels
            .iter()
            .zip(p)
            .map(|(v, q)| q.max(0.0) * (c - v).max(0.0))
            .sum();
        c - shortfall / alpha
    };
    Ok(levels
        .iter()
        .map(|&c| value(c))
        .fold(f64::NEG_INFINITY, f64::max))
}

/// Wasserstein-1 distance `sum_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`.
pub fn wasserstein1(levels: &[f64], p: &[f64], q: &[f64]) -> Result<f64, Error> {
    check(levels, p)?;
    check(levels, q)?;
    let (mut fp, mut fq, mut total) = (0.0, 0.0, 0.0);
    for j in 0..levels.len() - 1 {
        fp += p[j];
        fq += q[j];
        total += (levels[j + 1] - levels[j]) * (fp - fq).abs();
    }
    Ok(total)
}

/// Gap in true `CVaR_alpha` above which predictions within W1 distance `error` of the truth are
/// guaranteed to order two items correctly: `2 * error / alpha` (sufficient, not necessary).
pub fn cvar_order_gap(error: f64, alpha: f64) -> Result<f64, Error> {
    check_alpha(alpha)?;
    Ok(2.0 * error / alpha)
}

/// Lower-tail `CVaR_alpha` of each row of `rows`, a row-major `n x K` slice with `K` the number
/// of levels, written into `out` (length `n`). Allocates nothing.
pub fn lower_cvar_batch(
    levels: &[f64],
    rows: &[f64],
    alpha: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    check_levels(levels)?;
    check_alpha(alpha)?;
    let k = levels.len();
    if !rows.len().is_multiple_of(k) || rows.len() / k != out.len() {
        return Err(Error::Length);
    }
    for (p, o) in rows.chunks_exact(k).zip(out.iter_mut()) {
        *o = lower_cvar(levels, p, alpha)?;
    }
    Ok(())
}

/// [`lower_cvar_batch`] split across threads with rayon. Worth it only for large batches; see
/// the benchmarks.
#[cfg(feature = "parallel")]
pub fn lower_cvar_batch_par(
    levels: &[f64],
    rows: &[f64],
    alpha: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    use rayon::prelude::*;
    check_levels(levels)?;
    check_alpha(alpha)?;
    let k = levels.len();
    if !rows.len().is_multiple_of(k) || rows.len() / k != out.len() {
        return Err(Error::Length);
    }
    const CHUNK: usize = 4096;
    rows.par_chunks(CHUNK * k)
        .zip(out.par_chunks_mut(CHUNK))
        .try_for_each(|(r, o)| lower_cvar_batch(levels, r, alpha, o))
}

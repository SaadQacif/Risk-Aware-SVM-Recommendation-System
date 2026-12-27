//! Ranking scores from distributions; higher is better.

use crate::{risk, Error};

fn dense_rank(p: &[f64], s: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]).then(s[a].total_cmp(&s[b])));
    let mut rank = vec![0; p.len()];
    let mut current = 0;
    for (k, &i) in order.iter().enumerate() {
        let prev = if k > 0 { Some(order[k - 1]) } else { None };
        if prev.is_none_or(|j| p[i] != p[j] || s[i] != s[j]) {
            current += 1;
        }
        rank[i] = current;
    }
    rank
}

fn check_keys(primary: &[f64], secondary: &[f64]) -> Result<(), Error> {
    if primary.len() != secondary.len() {
        return Err(Error::Length);
    }
    if primary.iter().chain(secondary).any(|x| x.is_nan()) {
        return Err(Error::Argument);
    }
    Ok(())
}

/// Dense rank (from 1, higher is better) of the pairs `(primary, secondary)` in lexicographic
/// order. Primary values tie only when equal, so a strict primary order is never reversed by
/// the secondary key. Keys must not be NaN; `-0.0` and `0.0` are equal.
pub fn lexicographic(primary: &[f64], secondary: &[f64]) -> Result<Vec<usize>, Error> {
    check_keys(primary, secondary)?;
    let p: Vec<f64> = primary.iter().map(|x| x + 0.0).collect(); // -0.0 + 0.0 = 0.0
    let s: Vec<f64> = secondary.iter().map(|x| x + 0.0).collect();
    Ok(dense_rank(&p, &s))
}

/// [`lexicographic`] with approximate ties: primary values are first mapped to
/// `floor(x / tol + 1/2)`, so values in one cell of a grid of spacing `tol > 0` tie. Two values
/// that differ by more than `tol` are never reversed, provided `max |x| / tol < 2^51`.
pub fn lexicographic_tol(
    primary: &[f64],
    secondary: &[f64],
    tol: f64,
) -> Result<Vec<usize>, Error> {
    check_keys(primary, secondary)?;
    if tol.is_nan() || tol <= 0.0 {
        return Err(Error::Argument);
    }
    let p: Vec<f64> = primary
        .iter()
        .map(|x| (x / tol + 0.5).floor() + 0.0)
        .collect();
    let s: Vec<f64> = secondary.iter().map(|x| x + 0.0).collect();
    Ok(dense_rank(&p, &s))
}

/// Ranks of a set of distributions by CVaR, then the mean among exact ties.
pub fn cvar_scores(levels: &[f64], rows: &[Vec<f64>], alpha: f64) -> Result<Vec<usize>, Error> {
    let c = rows
        .iter()
        .map(|p| risk::lower_cvar(levels, p, alpha))
        .collect::<Result<Vec<_>, _>>()?;
    let m = rows
        .iter()
        .map(|p| risk::mean(levels, p))
        .collect::<Result<Vec<_>, _>>()?;
    lexicographic(&c, &m)
}

/// `-P(X <= cut)` for each distribution; ranking by it minimises expected dislikes in a top-k list.
pub fn dislike_scores(levels: &[f64], rows: &[Vec<f64>], cut: f64) -> Result<Vec<f64>, Error> {
    rows.iter()
        .map(|p| risk::prob_at_most(levels, p, cut).map(|x| -x))
        .collect()
}

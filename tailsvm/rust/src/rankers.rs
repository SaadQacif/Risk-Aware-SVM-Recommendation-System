//! Ranking scores from distributions; higher is better.

use crate::{risk, Error};

const DECIMALS: f64 = 1e12;

/// Dense rank (higher is better) of the pairs `(primary, secondary)` in lexicographic order.
/// Primary values equal to 12 decimals count as tied, so a strict primary order is never
/// reversed by the secondary key.
pub fn lexicographic(primary: &[f64], secondary: &[f64]) -> Vec<f64> {
    assert_eq!(
        primary.len(),
        secondary.len(),
        "primary and secondary must have equal length"
    );
    let p: Vec<f64> = primary
        .iter()
        .map(|x| (x * DECIMALS).round() / DECIMALS)
        .collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| {
        p[a].total_cmp(&p[b])
            .then(secondary[a].total_cmp(&secondary[b]))
    });
    let mut rank = vec![0.0; p.len()];
    let mut current = 0.0;
    for (k, &i) in order.iter().enumerate() {
        if k == 0 || p[i] != p[order[k - 1]] || secondary[i] != secondary[order[k - 1]] {
            current += 1.0;
        }
        rank[i] = current;
    }
    rank
}

/// Scores of a set of distributions by CVaR, ranked lexicographically with the mean.
pub fn cvar_scores(levels: &[f64], rows: &[Vec<f64>], alpha: f64) -> Result<Vec<f64>, Error> {
    let c = rows
        .iter()
        .map(|p| risk::lower_cvar(levels, p, alpha))
        .collect::<Result<Vec<_>, _>>()?;
    let m = rows
        .iter()
        .map(|p| risk::mean(levels, p))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(lexicographic(&c, &m))
}

/// `-P(X <= cut)` for each distribution; ranking by it minimises expected dislikes in a top-k list.
pub fn dislike_scores(levels: &[f64], rows: &[Vec<f64>], cut: f64) -> Result<Vec<f64>, Error> {
    rows.iter()
        .map(|p| risk::prob_at_most(levels, p, cut).map(|x| -x))
        .collect()
}

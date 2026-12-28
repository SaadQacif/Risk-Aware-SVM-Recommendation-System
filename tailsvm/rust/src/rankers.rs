//! Ranking scores from distributions; higher is better.

use crate::{risk, Error};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::HashMap;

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

/// The cell of a primary value: an exact integer for a finite value, or the infinity itself.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Cell {
    NegInf,
    Finite(BigInt),
    PosInf,
}

const U: f64 = f64::EPSILON / 2.0;
const ETA: f64 = 5e-324;

/// `floor(x / tol + 1/2)` in exact rational arithmetic, for finite `x`.
fn exact_cell(x: f64, tol: f64) -> BigInt {
    if tol.is_infinite() {
        return BigInt::zero();
    }
    let half = BigRational::new(BigInt::one(), BigInt::from(2));
    (exact(x) / exact(tol) + half).floor().to_integer()
}

/// [`lexicographic`] with approximate ties: each finite primary value `x` is first mapped to
/// its cell `floor(x / tol + 1/2)`, computed exactly, and an infinite value is its own cell, so
/// values in one cell of a grid of spacing `tol > 0` tie and equal infinite keys tie. Two
/// values that differ by more than `tol` are in different cells and are never reversed,
/// whatever their size. The float value `t = fl(fl(x / tol) + 1/2)` decides the cell when it is
/// further than `4u(|t| + 1) + eta` from every integer and `|t| < 2^52`; every other cell is
/// computed in rational arithmetic (docs/theory.md, the corollary to Theorem 19).
pub fn lexicographic_tol(
    primary: &[f64],
    secondary: &[f64],
    tol: f64,
) -> Result<Vec<usize>, Error> {
    check_keys(primary, secondary)?;
    if tol.is_nan() || tol <= 0.0 {
        return Err(Error::Argument);
    }
    let s: Vec<f64> = secondary.iter().map(|x| x + 0.0).collect();
    let mut fast: Vec<f64> = Vec::with_capacity(primary.len());
    let mut sure = true;
    for &x in primary {
        if !x.is_finite() {
            fast.push(x);
            continue;
        }
        let t = x / tol + 0.5;
        let f = t.floor();
        let margin = 4.0 * U * (t.abs() + 1.0) + ETA;
        if t.abs() < 4503599627370496.0 && t - f > margin && f + 1.0 - t > margin {
            fast.push(f + 0.0);
        } else {
            sure = false;
            break;
        }
    }
    if sure {
        return Ok(dense_rank(&fast, &s));
    }
    // some cell is near a boundary or beyond 2^52: rank the exact cells
    let cells: Vec<Cell> = primary
        .iter()
        .map(|&x| {
            if x == f64::INFINITY {
                Cell::PosInf
            } else if x == f64::NEG_INFINITY {
                Cell::NegInf
            } else {
                Cell::Finite(exact_cell(x, tol))
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..primary.len()).collect();
    order.sort_by(|&a, &b| cells[a].cmp(&cells[b]).then(s[a].total_cmp(&s[b])));
    let mut rank = vec![0; primary.len()];
    let mut current = 0;
    for (k, &i) in order.iter().enumerate() {
        if k == 0 || cells[i] != cells[order[k - 1]] || s[i] != s[order[k - 1]] {
            current += 1;
        }
        rank[i] = current;
    }
    Ok(rank)
}

fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("validated inputs are finite")
}

/// Dense ranks (from 1, higher is better) of the exact pairs `(CVaR_alpha(p*), E[p*])` of the
/// rows in lexicographic order (docs/theory.md, the corollary to Theorem 19). The CVaRs are computed in
/// floating point and sorted; neighbours further apart than twice [`risk::cvar_rounding_bound`]
/// are in the order of their exact CVaRs (Theorem 19), so the sorted values split into groups
/// at those gaps, and inside a group of two or more rows the pairs are compared exactly. When
/// every row of a group provably has `p*_1 >= alpha`, every exact CVaR is `v_1` and the group
/// is ordered by its means, in floating point where neighbouring means are more than twice
/// their rounding bound apart (Proposition 22) and exactly elsewhere.
pub fn cvar_scores(levels: &[f64], rows: &[Vec<f64>], alpha: f64) -> Result<Vec<usize>, Error> {
    let c = rows
        .iter()
        .map(|p| risk::lower_cvar(levels, p, alpha))
        .collect::<Result<Vec<_>, _>>()?;
    let twice = 2.0 * risk::cvar_rounding_bound(levels, alpha)?;
    let (first_at_least_alpha, mean_gap) = risk::bottom_tests(levels, alpha);
    let n = c.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
    let members: Vec<f64> = rows.iter().flatten().map(|&x| x.max(0.0)).collect();
    let e = risk::scale(&members).max(risk::scale(&[alpha]));
    let ev = risk::scale(levels);
    let levels_q: Vec<BigInt> = levels.iter().map(|&v| risk::dyadic(v, ev)).collect();
    let alpha_q = risk::dyadic(alpha, e);
    let mut cache: HashMap<Vec<u64>, risk::ExactKey> = HashMap::new();
    let (mut rank, mut current, mut start) = (vec![0; n], 0, 0);
    while start < n {
        // fl(c_i - c_{i-1}) > 2B implies the exact difference exceeds 2B (rounding is monotone)
        let mut end = start + 1;
        while end < n && c[order[end]] - c[order[end - 1]] <= twice {
            end += 1;
        }
        let mut key_of = |i: usize| {
            let bits: Vec<u64> = rows[i]
                .iter()
                .map(|x| (x.max(0.0) + 0.0).to_bits())
                .collect();
            cache
                .entry(bits)
                .or_insert_with(|| risk::exact_key(&levels_q, &rows[i], &alpha_q, e))
                .clone()
        };
        let group = &order[start..end];
        if end - start == 1 {
            current += 1;
            rank[order[start]] = current;
            start = end;
            continue;
        }
        let mut at_bottom = true;
        for &i in group {
            at_bottom &= risk::first_normalised(levels, &rows[i])? >= first_at_least_alpha;
        }
        if at_bottom {
            // every exact CVaR is v_1: the exact means decide, filtered by the float means
            let mut by_mean = Vec::with_capacity(group.len());
            for &i in group {
                by_mean.push((risk::mean(levels, &rows[i])?, i));
            }
            by_mean.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut a = 0;
            while a < by_mean.len() {
                let mut b = a + 1;
                while b < by_mean.len() && by_mean[b].0 - by_mean[b - 1].0 <= mean_gap {
                    b += 1;
                }
                if b - a == 1 {
                    current += 1;
                    rank[by_mean[a].1] = current;
                    a = b;
                    continue;
                }
                let mut keyed: Vec<(risk::ExactKey, usize)> =
                    by_mean[a..b].iter().map(|&(_, i)| (key_of(i), i)).collect();
                keyed.sort_by(|x, y| x.0.cmp_mean(&y.0));
                for k in 0..keyed.len() {
                    if k == 0 || keyed[k].0.cmp_mean(&keyed[k - 1].0) != std::cmp::Ordering::Equal {
                        current += 1;
                    }
                    rank[keyed[k].1] = current;
                }
                a = b;
            }
        } else {
            let mut keyed: Vec<(risk::ExactKey, usize)> =
                group.iter().map(|&i| (key_of(i), i)).collect();
            keyed.sort_by(|x, y| x.0.cmp_pair(&y.0));
            for k in 0..keyed.len() {
                if k == 0 || keyed[k].0.cmp_pair(&keyed[k - 1].0) != std::cmp::Ordering::Equal {
                    current += 1;
                }
                rank[keyed[k].1] = current;
            }
        }
        start = end;
    }
    Ok(rank)
}

/// `-P(X <= cut)` for each distribution; ranking by it minimises expected dislikes in a top-k list.
pub fn dislike_scores(levels: &[f64], rows: &[Vec<f64>], cut: f64) -> Result<Vec<f64>, Error> {
    rows.iter()
        .map(|p| risk::prob_at_most(levels, p, cut).map(|x| -x))
        .collect()
}

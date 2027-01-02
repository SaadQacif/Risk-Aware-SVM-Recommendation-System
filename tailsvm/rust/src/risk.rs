// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Risk summaries of a discrete distribution over ordered levels.
//!
//! A row `q` is accepted when every entry is finite and at least `-ATOL` and the row sums to 1
//! within `ATOL`; it stands for `p* = max(q, 0) / sum(max(q, 0))`, and every function evaluates
//! `p*`. Results are returned in their exact range. [`lower_cvar`] computes
//! `CVaR = v_K - sum_{j<K} d_j min(F_j / alpha, 1)`, whose terms are all non-negative, and is
//! within [`cvar_rounding_bound`] of the exact CVaR of `p*` (docs/theory.md, Theorem 19).

use crate::Error;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Tolerance for a probability vector's sum and for negative rounding error.
pub const ATOL: f64 = 1e-9;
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

/// An exponent `e` such that every value is an integer multiple of `2^-e`.
pub(crate) fn scale(values: &[f64]) -> u32 {
    values
        .iter()
        .filter(|x| **x != 0.0)
        .map(|x| {
            let biased = ((x.to_bits() >> 52) & 0x7ff) as u32;
            if biased == 0 {
                1074
            } else {
                1075u32.saturating_sub(biased)
            }
        })
        .max()
        .unwrap_or(0)
}

/// The integer `x * 2^e`, exact when `x` is a multiple of `2^-e`.
pub(crate) fn dyadic(x: f64, e: u32) -> BigInt {
    let q =
        BigRational::from_float(x).expect("finite") * BigRational::from_integer(BigInt::one() << e);
    q.to_integer()
}

/// Integers `(N, M, S)` with `CVaR_alpha(p*) = N / (alpha S 2^(ev + e))` and
/// `E[p*] = M / (S 2^ev)` for `p* = q / sum(q)`, `q = max(row, 0)`; levels are scaled by `2^ev`
/// and alpha by `2^e`. Two rows compare by cross-multiplication, with no division.
#[derive(Clone)]
pub(crate) struct ExactKey {
    n: BigInt,
    m: BigInt,
    s: BigInt,
}

impl ExactKey {
    /// Lexicographic comparison of the exact `(CVaR, mean)` of two keys of one ranking.
    pub(crate) fn cmp_pair(&self, other: &ExactKey) -> std::cmp::Ordering {
        (&self.n * &other.s)
            .cmp(&(&other.n * &self.s))
            .then_with(|| (&self.m * &other.s).cmp(&(&other.m * &self.s)))
    }
}

impl ExactKey {
    /// Comparison of the exact means of two keys of one ranking.
    pub(crate) fn cmp_mean(&self, other: &ExactKey) -> std::cmp::Ordering {
        (&self.m * &other.s).cmp(&(&other.m * &self.s))
    }
}

/// The normalised first probability `fl(max(p_1, 0) / s)`, computed as [`mean`] computes it.
pub(crate) fn first_normalised(levels: &[f64], p: &[f64]) -> Result<f64, Error> {
    let s = check(levels, p)?;
    Ok(p[0].max(0.0) / s)
}

/// Two floats for the CVaR ranker: `T` such that a row whose normalised `p_1` is at least `T`
/// has `p*_1 >= alpha`, so that its exact CVaR is `v_1`, and twice the rounding bound of the
/// mean (docs/theory.md, Proposition 22), both evaluated exactly and rounded up. The normalised
/// `p_1` is `p*_1 (1 + phi) + e` with `|phi| <= gamma_K` and `|e| <= eta / 2`.
pub(crate) fn bottom_tests(levels: &[f64], alpha: f64) -> (f64, f64) {
    let q = |x: f64| BigRational::from_float(x).expect("finite");
    let k = levels.len();
    let u = BigRational::new(BigInt::one(), BigInt::one() << 53);
    let eta = BigRational::new(BigInt::one(), BigInt::one() << 1074);
    let gamma = |m: usize| {
        let m = BigRational::from_integer(BigInt::from(m));
        &m * &u / (BigRational::one() - &m * &u)
    };
    let (lo, hi) = (q(levels[0]).abs(), q(levels[k - 1]).abs());
    let big = if lo > hi { lo } else { hi };
    let half = BigRational::new(BigInt::one(), BigInt::from(2));
    let first = q(alpha) * (BigRational::one() + gamma(k)) + &eta * &half;
    let kk = BigRational::from_integer(BigInt::from(k));
    let gap = BigRational::from_integer(BigInt::from(2))
        * (gamma(2 * k + 1) * &big + kk * &eta * (&big + BigRational::one()));
    (float_up(&first), float_up(&gap))
}

pub(crate) fn exact_key(levels: &[BigInt], row: &[f64], alpha: &BigInt, e: u32) -> ExactKey {
    let q: Vec<BigInt> = row.iter().map(|&x| dyadic(x.max(0.0), e)).collect();
    let s = q.iter().fold(BigInt::zero(), |acc, x| acc + x);
    let mut remaining = alpha * &s; // alpha s, scaled by 2^(2e)
    let mut n = BigInt::zero();
    for (v, x) in levels.iter().zip(&q) {
        if remaining <= BigInt::zero() {
            break;
        }
        let shifted = x << e;
        let take = if shifted < remaining {
            shifted
        } else {
            remaining.clone()
        };
        n += v * &take;
        remaining -= take;
    }
    let m = levels
        .iter()
        .zip(&q)
        .fold(BigInt::zero(), |acc, (v, x)| acc + v * x);
    ExactKey { n, m, s }
}

/// The nearest float to the rational `x`, ties to even.
pub(crate) fn nearest(x: &BigRational) -> f64 {
    if x.is_negative() {
        return -nearest(&-x);
    }
    let q = |y: f64| BigRational::from_float(y).expect("finite");
    if x > &q(f64::MAX) {
        // above the largest float by at least half an ulp rounds to infinity; a CVaR never is
        return f64::MAX;
    }
    let mut lo = x.to_f64().unwrap_or(0.0).clamp(0.0, f64::MAX);
    while lo > 0.0 && &q(lo) > x {
        lo = next_down(lo);
    }
    while next_up(lo) <= f64::MAX && &q(next_up(lo)) <= x {
        lo = next_up(lo);
    }
    if &q(lo) == x {
        return lo;
    }
    let hi = next_up(lo);
    let twice = x * BigRational::from_integer(BigInt::from(2));
    match twice.cmp(&(q(lo) + q(hi))) {
        std::cmp::Ordering::Less => lo,
        std::cmp::Ordering::Greater => hi,
        std::cmp::Ordering::Equal => {
            if lo.to_bits() % 2 == 0 {
                lo
            } else {
                hi
            }
        }
    }
}

/// Lower-tail `CVaR_alpha` of `p*` computed in exact integer arithmetic and rounded once to the
/// nearest float, so the result is correctly rounded whatever the levels; [`lower_cvar`] is
/// within [`cvar_rounding_bound`] but can cancel when the levels are far apart.
pub fn lower_cvar_correctly_rounded(levels: &[f64], p: &[f64], alpha: f64) -> Result<f64, Error> {
    check(levels, p)?;
    check_alpha(alpha)?;
    let clipped: Vec<f64> = p.iter().map(|x| x.max(0.0)).collect();
    let e = scale(&clipped).max(scale(&[alpha]));
    let ev = scale(levels);
    let levels_q: Vec<BigInt> = levels.iter().map(|&v| dyadic(v, ev)).collect();
    let alpha_q = dyadic(alpha, e);
    let key = exact_key(&levels_q, p, &alpha_q, e);
    let den = (alpha_q * key.s) << ev;
    Ok(nearest(&BigRational::new(key.n, den)))
}

/// Upper bound on `|lower_cvar(levels, p, alpha) - CVaR_alpha(p*)|` for every accepted row:
/// `gamma_{3K} (v_K - v_1) + u max(|v_1|, |v_K|) + 3 K eta (1 + (v_K - v_1) / alpha)`
/// (docs/theory.md, Theorem 19). The expression is evaluated in exact rational arithmetic and
/// the smallest float not below it is returned, infinity if it exceeds the largest float, so
/// the value is itself a valid bound. Two CVaRs on the same levels that differ by more than
/// twice this bound are in the order of the exact CVaRs of their rows.
pub fn cvar_rounding_bound(levels: &[f64], alpha: f64) -> Result<f64, Error> {
    check_levels(levels)?;
    check_alpha(alpha)?;
    let q = |x: f64| BigRational::from_float(x).expect("finite");
    let u = BigRational::new(BigInt::one(), BigInt::one() << 53);
    let eta = BigRational::new(BigInt::one(), BigInt::one() << 1074);
    let (lo, hi) = (q(levels[0]), q(levels[levels.len() - 1]));
    Ok(float_up(&bound(
        levels.len(),
        &u,
        &eta,
        &lo,
        &hi,
        &q(alpha),
    )))
}

/// The bound of Theorem 19 in exact arithmetic for a format with unit roundoff `u` and smallest
/// positive number `eta`. When `3Ku >= 1`, `gamma_3K` is undefined and the bound is the spread:
/// the computed and the exact CVaR both lie in `[v_1, v_K]`.
pub(crate) fn bound(
    k: usize,
    u: &BigRational,
    eta: &BigRational,
    lo: &BigRational,
    hi: &BigRational,
    alpha: &BigRational,
) -> BigRational {
    let m = BigRational::from_integer(BigInt::from(3 * k));
    let spread = hi - lo;
    let mu = &m * u;
    if mu >= BigRational::one() {
        return spread;
    }
    let gamma = &mu / (BigRational::one() - &mu);
    let big = if lo.abs() > hi.abs() {
        lo.abs()
    } else {
        hi.abs()
    };
    gamma * &spread + u * big + m * eta * (BigRational::one() + spread / alpha)
}

/// The smallest float not below the non-negative rational `x`, or infinity.
fn float_up(x: &BigRational) -> f64 {
    let largest = BigRational::from_float(f64::MAX).expect("finite");
    if x > &largest {
        return f64::INFINITY;
    }
    let estimate = x.to_f64().unwrap_or(f64::MAX);
    let mut f = if estimate.is_finite() && estimate >= 0.0 {
        estimate
    } else {
        f64::MAX
    };
    let q = |y: f64| BigRational::from_float(y).expect("finite");
    while &q(f) < x {
        f = next_up(f);
    }
    while f > 0.0 {
        let below = next_down(f);
        if &q(below) < x {
            break;
        }
        f = below;
    }
    f
}

/// The largest float not above the rational `x`, for `x` within the range of the floats.
pub(crate) fn float_down(x: &BigRational) -> f64 {
    let f = nearest(x);
    if &BigRational::from_float(f).expect("finite") <= x {
        f
    } else if f > 0.0 {
        next_down(f)
    } else {
        -next_up(-f) // the next float below a zero or negative f
    }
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

/// The next float below a positive finite `x`.
fn next_down(x: f64) -> f64 {
    f64::from_bits(x.to_bits() - 1)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn q(x: f64) -> BigRational {
        BigRational::from_float(x).unwrap()
    }

    #[test]
    fn scale_makes_every_value_an_integer() {
        assert_eq!(scale(&[]), 0);
        assert_eq!(scale(&[0.0, -0.0]), 0);
        assert_eq!(scale(&[1.0]), 52);
        assert_eq!(scale(&[3.0, 0.5]), 53);
        assert_eq!(scale(&[5e-324]), 1074);
        assert_eq!(scale(&[2f64.powi(-1022)]), 1074);
        assert_eq!(scale(&[2f64.powi(60)]), 0);
        for &x in &[0.1, 1e-300, 5e-324, 3.75, 1e20] {
            let e = scale(&[x]);
            let scaled = q(x) * BigRational::from_integer(BigInt::one() << e);
            assert!(scaled.is_integer(), "{x}");
        }
    }

    #[test]
    fn the_bound_is_the_spread_once_3ku_reaches_1() {
        // binary64 needs more than 3e15 levels, so the expression is checked with the unit
        // roundoff of binary16, where 683 levels suffice
        let r = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));
        let (u, eta) = (r(1, 2048), r(1, 1 << 24));
        let (lo, hi, a) = (r(0, 1), r(699, 1), r(1, 1));
        assert_eq!(bound(700, &u, &eta, &lo, &hi, &a), r(699, 1));
        assert_eq!(bound(683, &u, &eta, &lo, &hi, &a), r(699, 1));
        assert_eq!(bound(683, &r(1, 3 * 683), &eta, &lo, &hi, &a), r(699, 1));
        let mu = r(2046, 2048);
        let gamma = &mu / (r(1, 1) - &mu);
        let expected = gamma * r(699, 1) + &u * r(699, 1) + r(2046, 1) * &eta * r(700, 1);
        assert_eq!(bound(682, &u, &eta, &lo, &hi, &a), expected);
    }

    #[test]
    fn float_up_is_the_smallest_float_not_below_x() {
        assert_eq!(float_up(&q(0.5)), 0.5);
        assert_eq!(float_up(&BigRational::zero()), 0.0);
        let third = BigRational::new(BigInt::one(), BigInt::from(3));
        let f = float_up(&third);
        assert!(q(f) >= third && q(next_down(f)) < third);
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 1100);
        assert_eq!(float_up(&tiny), 5e-324);
        let huge = BigRational::from_integer(BigInt::one() << 1100);
        assert_eq!(float_up(&huge), f64::INFINITY);
        assert_eq!(float_up(&q(f64::MAX)), f64::MAX);
    }

    #[test]
    fn float_down_is_the_largest_float_not_above_x() {
        let third = BigRational::new(BigInt::one(), BigInt::from(3));
        for x in [third.clone(), -&third, &third * &third, -(&third * &third)] {
            let f = float_down(&x);
            let above = if f < 0.0 { -next_down(-f) } else { next_up(f) };
            assert!(q(f) <= x && x < q(above));
        }
        for f in [0.0, 0.5, -0.5, 5e-324, -5e-324, f64::MAX, f64::MIN] {
            assert_eq!(float_down(&q(f)).to_bits(), f.to_bits());
        }
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 1100);
        assert_eq!(float_down(&tiny).to_bits(), 0.0f64.to_bits());
        assert_eq!(float_down(&-&tiny), -5e-324);
        let just_below_one = BigRational::one() - &tiny;
        assert_eq!(float_down(&just_below_one), next_down(1.0));
        assert_eq!(float_down(&-just_below_one), -1.0);
    }

    #[test]
    fn nearest_rounds_to_nearest_with_ties_to_even() {
        let one = BigRational::one();
        let ulp = q(f64::EPSILON);
        let half_ulp = &ulp / BigRational::from_integer(BigInt::from(2));
        assert_eq!(nearest(&one), 1.0);
        assert_eq!(nearest(&(&one + &half_ulp)), 1.0); // tie: 1 is even
        let odd = &one + &ulp;
        assert_eq!(nearest(&(&odd + &half_ulp)), 1.0 + 2.0 * f64::EPSILON); // tie: up to even
        let quarter = &half_ulp / BigRational::from_integer(BigInt::from(2));
        assert_eq!(nearest(&(&one + &half_ulp + &quarter)), 1.0 + f64::EPSILON);
        assert_eq!(nearest(&(&one + &quarter)), 1.0);
        assert_eq!(nearest(&-(&one + &quarter)), -1.0);
        let third = BigRational::new(BigInt::one(), BigInt::from(3));
        assert_eq!(nearest(&third), 1.0 / 3.0);
        assert_eq!(nearest(&BigRational::zero()), 0.0);
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 1076);
        assert_eq!(nearest(&tiny), 0.0);
        let near_tiny = BigRational::new(BigInt::from(3), BigInt::one() << 1076);
        assert_eq!(nearest(&near_tiny), 5e-324);
    }

    #[test]
    fn bottom_tests_are_the_rounded_up_exact_bounds() {
        let u = BigRational::new(BigInt::one(), BigInt::one() << 53);
        let eta = BigRational::new(BigInt::one(), BigInt::one() << 1074);
        let gamma = |m: i64| {
            let m = BigRational::from_integer(BigInt::from(m));
            &m * &u / (BigRational::one() - &m * &u)
        };
        for &(levels, alpha) in &[
            (&[1.0, 2.0, 3.0, 4.0, 5.0][..], 0.2),
            (&[-7.0, 0.0, 3.0][..], 0.5),
        ] {
            let (t, gap) = bottom_tests(levels, alpha);
            let k = levels.len() as i64;
            let first = q(alpha) * (BigRational::one() + gamma(k))
                + &eta / BigRational::from_integer(BigInt::from(2));
            assert!(q(t) >= first && q(next_down(t)) < first);
            let v = q(levels[0]).abs().max(q(levels[levels.len() - 1]).abs());
            let exact = BigRational::from_integer(BigInt::from(2))
                * (gamma(2 * k + 1) * &v
                    + BigRational::from_integer(BigInt::from(k))
                        * &eta
                        * (&v + BigRational::one()));
            assert!(q(gap) >= exact && q(next_down(gap)) < exact);
        }
    }

    #[test]
    fn the_normalised_first_probability_is_computed_as_the_mean_computes_it() {
        assert_eq!(first_normalised(&[0.0, 1.0], &[0.25, 0.75]).unwrap(), 0.25);
        let p = [0.3, 0.3 + 1e-12, 0.4 - 1e-12];
        let s: f64 = p.iter().sum();
        assert_eq!(first_normalised(&[0.0, 1.0, 2.0], &p).unwrap(), 0.3 / s);
        assert_eq!(
            first_normalised(&[0.0, 1.0], &[-1e-12, 1.0 + 1e-12]).unwrap(),
            0.0
        );
        assert!(first_normalised(&[0.0, 1.0], &[0.5, 0.6]).is_err());
    }
}

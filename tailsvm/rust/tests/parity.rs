// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

#[rustfmt::skip]
mod vectors;

use tailsvm::{conformal, rankers, risk};
use vectors::{CRC, CVAR, CVAR_RANK, LEX, LEX_TOL, RISK_FLOOR, W1S};

#[test]
fn cvar_matches_exact_values_by_both_forms() {
    for c in CVAR {
        let a = risk::lower_cvar(c.levels, c.probs, c.alpha).unwrap();
        let b = risk::lower_cvar_variational(c.levels, c.probs, c.alpha).unwrap();
        // the same IEEE operations as the Python implementation, so the same bits
        assert_eq!(
            risk::cvar_rounding_bound(c.levels, c.alpha).unwrap(),
            c.bound
        );
        assert_eq!(
            a.to_bits(),
            c.python.to_bits(),
            "form B {a} vs Python {}",
            c.python
        );
        assert_eq!(b.to_bits(), c.python_variational.to_bits(), "form C {b}");
        if c.float_case {
            // `value` is the exact CVaR rounded to the nearest float, so allow that half ulp
            let slack = c.value.abs() * f64::EPSILON;
            assert_eq!(
                risk::cvar_rounding_bound(c.levels, c.alpha).unwrap(),
                c.bound
            );
            assert!(
                (a - c.value).abs() <= c.bound + slack,
                "form B {a} vs {}",
                c.value
            );
            assert!(
                (b - c.value).abs() <= 2.0 * c.bound + slack,
                "form C {b} vs {}",
                c.value
            );
        } else {
            assert!((a - c.value).abs() < 1e-9, "form B {a} vs {}", c.value);
            assert!((b - c.value).abs() < 1e-9, "form C {b} vs {}", c.value);
        }
    }
}

#[test]
fn wasserstein_matches_exact_values_and_bounds_cvar() {
    for c in W1S {
        let d = risk::wasserstein1(c.levels, c.p, c.q).unwrap();
        assert!((d - c.value).abs() < 1e-9);
        for alpha in [0.1, 0.5, 1.0] {
            let gap = (risk::lower_cvar(c.levels, c.p, alpha).unwrap()
                - risk::lower_cvar(c.levels, c.q, alpha).unwrap())
            .abs();
            assert!(gap <= d / alpha + 1e-9);
        }
    }
}

#[test]
fn conformal_threshold_matches_the_exact_enumeration() {
    for c in CRC {
        let t = conformal::threshold(c.p_bad, c.y_bad, c.epsilon).unwrap();
        assert_eq!((t.lambda, t.feasible), (c.lambda, c.feasible));
        if c.float_boundary {
            assert!(t.exact_fallback);
        }
        let lam = t.lambda;
        let losses = conformal::exposure(c.p_bad, c.y_bad, lam).unwrap();
        let n = losses.len() as f64;
        let mean: f64 = losses.iter().sum::<f64>() / n;
        assert!(lam == 1.0 || n / (n + 1.0) * mean + 1.0 / (n + 1.0) <= c.epsilon + 1e-12);
    }
}

#[test]
fn lexicographic_ranks_match_sorting() {
    for c in LEX {
        assert_eq!(
            rankers::lexicographic(c.primary, c.secondary).unwrap(),
            c.rank.to_vec()
        );
    }
}

#[test]
fn boundary_case_and_input_errors() {
    let p: Vec<&[f64]> = vec![&[0.2, 0.7], &[0.4, 0.1]];
    let y: Vec<&[f64]> = vec![&[0.0, 0.0], &[0.0, 0.0]];
    assert_eq!(conformal::lambda_hat(&p, &y, 0.5).unwrap(), 0.0);
    assert_eq!(conformal::risk_floor(0.0, 100, 0.1).unwrap(), 0.0);
    assert!(conformal::risk_floor(0.0, 0, 0.1).is_err());
    assert!(risk::lower_cvar(&[1.0, 2.0], &[0.5, 0.6], 0.2).is_err());
    assert!(risk::lower_cvar(&[1.0, 2.0], &[0.5, 0.5], 0.0).is_err());
    assert!(conformal::lambda_hat(&p, &y, 1.0).is_err());
}

#[test]
fn cvar_ranks_are_the_ranks_of_the_exact_pairs() {
    for c in CVAR_RANK {
        let rows: Vec<Vec<f64>> = c.rows.iter().map(|r| r.to_vec()).collect();
        assert_eq!(
            rankers::cvar_scores(c.levels, &rows, c.alpha).unwrap(),
            c.rank.to_vec(),
            "{:?}",
            c.levels
        );
    }
}

#[test]
fn grid_ranks_use_the_exact_cells() {
    for c in LEX_TOL {
        assert_eq!(
            rankers::lexicographic_tol(c.primary, c.secondary, c.tol).unwrap(),
            c.rank.to_vec(),
            "{:?}",
            c.primary
        );
    }
}

#[test]
fn correctly_rounded_cvar_matches_the_rational_value() {
    for c in CVAR {
        let got = risk::lower_cvar_correctly_rounded(c.levels, c.probs, c.alpha).unwrap();
        assert_eq!(
            got.to_bits(),
            c.rounded.to_bits(),
            "{:?} {:?}",
            c.levels,
            c.probs
        );
    }
    let r = risk::lower_cvar_correctly_rounded(&[0.0, 1.0, 1e18], &[0.0, 1.0, 0.0], 0.5);
    assert_eq!(r.unwrap(), 1.0);
}

#[test]
fn risk_floor_matches_the_exact_values() {
    for c in RISK_FLOOR {
        let n = usize::try_from(c.n).expect("a 64-bit target");
        assert_eq!(
            conformal::risk_floor(c.r0, n, c.epsilon).unwrap().to_bits(),
            c.value.to_bits(),
            "n = {}",
            c.n
        );
        assert_eq!(
            conformal::risk_floor_certified(c.r0, n, c.epsilon)
                .unwrap()
                .to_bits(),
            c.certified.to_bits(),
            "certified, n = {}",
            c.n
        );
    }
}

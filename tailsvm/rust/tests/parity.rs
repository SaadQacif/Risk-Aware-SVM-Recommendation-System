#[rustfmt::skip]
mod vectors;

use tailsvm::{conformal, rankers, risk};
use vectors::{CRC, CVAR, LEX, W1S};

#[test]
fn cvar_matches_exact_values_by_both_forms() {
    for c in CVAR {
        let a = risk::lower_cvar(c.levels, c.probs, c.alpha).unwrap();
        let b = risk::lower_cvar_variational(c.levels, c.probs, c.alpha).unwrap();
        assert!((a - c.value).abs() < 1e-9, "form A {a} vs {}", c.value);
        assert!((b - c.value).abs() < 1e-9, "form C {b} vs {}", c.value);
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
fn conformal_threshold_matches_python() {
    for c in CRC {
        let lam = conformal::lambda_hat(c.p_bad, c.y_bad, c.epsilon).unwrap();
        assert_eq!(lam, c.lambda);
        let losses = conformal::exposure(c.p_bad, c.y_bad, lam).unwrap();
        let n = losses.len() as f64;
        let mean: f64 = losses.iter().sum::<f64>() / n;
        assert!(lam == 1.0 || n / (n + 1.0) * mean + 1.0 / (n + 1.0) <= c.epsilon + 1e-12);
    }
}

#[test]
fn lexicographic_ranks_match_python() {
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
    assert_eq!(conformal::risk_floor(0.0, 100, 0.1), 0.0);
    assert!(risk::lower_cvar(&[1.0, 2.0], &[0.5, 0.6], 0.2).is_err());
    assert!(risk::lower_cvar(&[1.0, 2.0], &[0.5, 0.5], 0.0).is_err());
    assert!(conformal::lambda_hat(&p, &y, 1.0).is_err());
}

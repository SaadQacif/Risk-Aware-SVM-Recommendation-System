// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Property-based tests of docs/theory.md, Proposition 11 and Theorem 2, and of the conformal
//! loss and the lexicographic ranker.

use proptest::prelude::*;
use tailsvm::{conformal, rankers, risk};

fn distribution(k: usize) -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (
        prop::collection::vec(0.05f64..3.0, k),
        prop::collection::vec(0.0f64..1.0, k),
    )
        .prop_map(|(steps, mut w)| {
            let mut acc = -1.0;
            let levels = steps
                .iter()
                .map(|s| {
                    acc += s;
                    acc
                })
                .collect();
            if w.iter().sum::<f64>() == 0.0 {
                w[0] = 1.0;
            }
            let s: f64 = w.iter().sum();
            (levels, w.iter().map(|x| x / s).collect())
        })
}

fn cvar(l: &[f64], p: &[f64], a: f64) -> f64 {
    risk::lower_cvar(l, p, a).unwrap()
}

proptest! {
    #[test]
    fn monotone_in_the_level((l, p) in distribution(5), a in 1e-3f64..1.0, b in 1e-3f64..1.0) {
        let (lo, hi) = (a.min(b), a.max(b));
        prop_assert!(cvar(&l, &p, lo) <= cvar(&l, &p, hi) + 1e-9);
        prop_assert!((cvar(&l, &p, 1.0) - risk::mean(&l, &p).unwrap()).abs() <= 1e-9);
    }

    #[test]
    fn translation_and_scale((l, p) in distribution(4), a in 1e-3f64..1.0,
                             shift in -5.0f64..5.0, scale in 0.01f64..5.0) {
        let moved: Vec<f64> = l.iter().map(|v| shift + scale * v).collect();
        let lhs = cvar(&moved, &p, a);
        prop_assert!((lhs - (shift + scale * cvar(&l, &p, a))).abs() <= 1e-7);
    }

    #[test]
    fn both_forms_agree((l, p) in distribution(6), a in 1e-6f64..1.0) {
        let v = risk::lower_cvar_variational(&l, &p, a).unwrap();
        prop_assert!((cvar(&l, &p, a) - v).abs() <= 1e-8 * (1.0 + v.abs()));
    }

    #[test]
    fn convex_under_mixtures((l, p) in distribution(5), (_, q) in distribution(5),
                             a in 1e-3f64..1.0, t in 0.0f64..1.0) {
        let m: Vec<f64> = p.iter().zip(&q).map(|(x, y)| t * x + (1.0 - t) * y).collect();
        prop_assert!(cvar(&l, &m, a) <= t * cvar(&l, &p, a) + (1.0 - t) * cvar(&l, &q, a) + 1e-9);
    }

    #[test]
    fn lipschitz_in_wasserstein((l, p) in distribution(5), (_, q) in distribution(5),
                                a in 1e-3f64..1.0) {
        let w = risk::wasserstein1(&l, &p, &q).unwrap();
        prop_assert!((cvar(&l, &p, a) - cvar(&l, &q, a)).abs() <= w / a + 1e-8);
    }

    #[test]
    fn batch_matches_rows(flat in prop::collection::vec(distribution(5), 1..40), a in 1e-3f64..1.0) {
        let l = &flat[0].0;
        let rows: Vec<f64> = flat.iter().flat_map(|(_, p)| p.clone()).collect();
        let mut out = vec![0.0; flat.len()];
        risk::lower_cvar_batch(l, &rows, a, &mut out).unwrap();
        for ((_, p), o) in flat.iter().zip(&out) {
            prop_assert_eq!(*o, cvar(l, p, a));
        }
    }

    #[test]
    fn lexicographic_keeps_every_strict_order(
        pairs in prop::collection::vec((0u32..20, -5.0f64..5.0), 2..30)
    ) {
        let primary: Vec<f64> = pairs.iter().map(|(p, _)| *p as f64 / 7.0).collect();
        let secondary: Vec<f64> = pairs.iter().map(|(_, s)| *s).collect();
        let r = rankers::lexicographic(&primary, &secondary).unwrap();
        for i in 0..r.len() {
            for j in 0..r.len() {
                if primary[i] > primary[j] + 1e-11 {
                    prop_assert!(r[i] > r[j]);
                }
            }
        }
    }

    #[test]
    fn conformal_loss_is_non_increasing(
        users in prop::collection::vec(prop::collection::vec((0.0f64..1.0, any::<bool>()), 1..6), 1..8),
        a in 0.0f64..1.0, b in 0.0f64..1.0
    ) {
        let p_rows: Vec<Vec<f64>> = users.iter().map(|u| u.iter().map(|x| x.0).collect()).collect();
        let y_rows: Vec<Vec<f64>> = users.iter().map(|u| u.iter().map(|x| x.1 as u8 as f64).collect()).collect();
        let p: Vec<&[f64]> = p_rows.iter().map(|v| v.as_slice()).collect();
        let y: Vec<&[f64]> = y_rows.iter().map(|v| v.as_slice()).collect();
        let (lo, hi) = (a.min(b), a.max(b));
        let e_lo = conformal::exposure(&p, &y, lo).unwrap();
        let e_hi = conformal::exposure(&p, &y, hi).unwrap();
        for (x, z) in e_hi.iter().zip(&e_lo) {
            prop_assert!(*x <= *z + 1e-12);
        }
    }
}

#[test]
fn invalid_input_is_an_error_not_a_panic() {
    use tailsvm::Error;
    assert_eq!(
        risk::lower_cvar(&[1.0, f64::NAN], &[0.5, 0.5], 0.5),
        Err(Error::Levels)
    );
    assert_eq!(
        risk::lower_cvar(&[1.0, f64::INFINITY], &[0.5, 0.5], 0.5),
        Err(Error::Levels)
    );
    assert_eq!(risk::lower_cvar(&[], &[], 0.5), Err(Error::Levels));
    assert_eq!(
        risk::lower_cvar(&[1.0, 2.0], &[f64::NAN, 1.0], 0.5),
        Err(Error::Probabilities)
    );
    assert_eq!(
        risk::lower_cvar(&[1.0, 2.0], &[0.5, 0.5], f64::NAN),
        Err(Error::Alpha)
    );
    let mut out = vec![0.0; 2];
    assert_eq!(
        risk::lower_cvar_batch(&[1.0, 2.0], &[0.5, 0.5, 1.0], 0.5, &mut out),
        Err(Error::Length)
    );
    assert_eq!(
        rankers::lexicographic(&[1.0], &[1.0, 2.0]),
        Err(Error::Length)
    );
    let empty: Vec<&[f64]> = vec![];
    assert_eq!(
        conformal::lambda_hat(&empty, &empty, 0.1),
        Err(Error::Candidates)
    );
}

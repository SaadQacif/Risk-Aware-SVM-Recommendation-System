// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Each input check and documented output of tailsvm/SPEC.md, pinned exactly, so that a change
//! to a check or a formula fails a test (these were found by mutation testing).

use tailsvm::{conformal, rankers, risk, Error};

#[test]
fn rows_are_normalised_before_every_summary() {
    let levels = [0.0, 1.0];
    let q = [0.5 + 4e-10, 0.5 + 4e-10]; // sums to 1 + 8e-10, accepted
    assert_eq!(risk::mean(&levels, &q).unwrap(), 0.5);
    assert_eq!(risk::prob_at_most(&levels, &q, 0.0).unwrap(), 0.5);
    assert_eq!(risk::lower_cvar(&levels, &q, 1.0).unwrap(), 0.5);
    assert_eq!(risk::wasserstein1(&levels, &q, &[1.0, 0.0]).unwrap(), 0.5);
    assert_eq!(risk::wasserstein1(&levels, &[1.0, 0.0], &q).unwrap(), 0.5);
}

#[test]
fn tolerance_boundaries_are_inclusive() {
    // an entry of exactly -ATOL is accepted
    assert!(risk::mean(&[0.0, 1.0], &[-risk::ATOL, 1.0]).is_ok());
    assert!(risk::mean(&[0.0, 1.0], &[-2.0 * risk::ATOL, 1.0]).is_err());
    // a spread of exactly half the largest float is accepted, and anything above it is not
    let half = f64::MAX / 2.0;
    assert!(risk::lower_cvar(&[0.0, half], &[0.5, 0.5], 0.5).is_ok());
    assert_eq!(
        risk::lower_cvar(&[0.0, half * (1.0 + f64::EPSILON)], &[0.5, 0.5], 0.5),
        Err(Error::Levels)
    );
    assert_eq!(risk::cvar_order_gap(0.0, 0.5).unwrap(), 0.0);
    assert_eq!(
        risk::cvar_order_gap(f64::INFINITY, 0.5).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn batch_shapes_are_checked_one_by_one() {
    let levels = [1.0, 2.0];
    let mut one = [0.0];
    let mut two = [0.0; 2];
    assert_eq!(
        risk::lower_cvar_batch(&levels, &[0.5, 0.5, 0.5], 0.5, &mut one),
        Err(Error::Length)
    );
    assert_eq!(
        risk::lower_cvar_batch(&levels, &[0.5, 0.5], 0.5, &mut two),
        Err(Error::Length)
    );
    risk::lower_cvar_batch(&levels, &[0.5, 0.5, 1.0, 0.0], 0.5, &mut two).unwrap();
    assert_eq!(two, [1.0, 1.0]);
}

#[cfg(feature = "parallel")]
#[test]
fn the_parallel_batch_is_bitwise_the_serial_one() {
    let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
    let n = 20_011; // not a multiple of the chunk size
    let mut rows = Vec::with_capacity(5 * n);
    let mut state: u64 = 12345;
    for _ in 0..n {
        let mut w = [0.0; 5];
        for x in &mut w {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *x = (state >> 11) as f64 / (1u64 << 53) as f64;
        }
        let s: f64 = w.iter().sum();
        rows.extend(w.iter().map(|x| x / s));
    }
    let (mut serial, mut parallel) = (vec![0.0; n], vec![0.0; n]);
    risk::lower_cvar_batch(&levels, &rows, 0.2, &mut serial).unwrap();
    for _ in 0..3 {
        risk::lower_cvar_batch_par(&levels, &rows, 0.2, &mut parallel).unwrap();
        assert!(serial
            .iter()
            .zip(&parallel)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(
        risk::lower_cvar_batch_par(&levels, &rows[1..], 0.2, &mut parallel),
        Err(Error::Length)
    );
    rows[5 * 7000] = 2.0; // one invalid row
    assert_eq!(
        risk::lower_cvar_batch_par(&levels, &rows, 0.2, &mut parallel),
        Err(Error::Probabilities)
    );
}

#[test]
fn signed_zeros_are_equal_keys_even_when_the_secondary_differs() {
    // with -0.0 sorted before 0.0, the secondary key would be ignored at the tie
    assert_eq!(
        rankers::lexicographic(&[-0.0, 0.0], &[2.0, 1.0]).unwrap(),
        vec![2, 1]
    );
    assert_eq!(
        rankers::lexicographic(&[0.0, -0.0], &[-0.0, 0.0]).unwrap(),
        vec![1, 1]
    );
    assert_eq!(
        rankers::lexicographic_tol(&[-0.1, 0.1], &[2.0, 1.0], 1.0).unwrap(),
        vec![2, 1]
    );
}

#[test]
fn the_tie_grid_is_floor_of_x_over_tol_plus_one_half() {
    let x = [-0.51, -0.49, 0.0, 0.49, 0.51, 1.49, 1.51];
    let same = [0.0; 7];
    assert_eq!(
        rankers::lexicographic_tol(&x, &same, 1.0).unwrap(),
        vec![1, 2, 2, 2, 3, 3, 4]
    );
    let y: Vec<f64> = x.iter().map(|v| v * 0.25).collect();
    assert_eq!(
        rankers::lexicographic_tol(&y, &same, 0.25).unwrap(),
        vec![1, 2, 2, 2, 3, 3, 4]
    );
}

#[test]
fn candidate_sets_are_checked_condition_by_condition() {
    let ok_p: &[f64] = &[0.2, 0.5];
    let ok_y: &[f64] = &[1.0, 0.0];
    let cases: [(&[f64], &[f64]); 5] = [
        (&[], &[]),
        (&[0.2], &[1.0, 0.0]),
        (&[1.5, 0.2], &[1.0, 0.0]),
        (&[-0.1, 0.2], &[1.0, 0.0]),
        (&[0.2, 0.5], &[2.0, 0.0]),
    ];
    for (p, y) in cases {
        let ps: Vec<&[f64]> = vec![ok_p, p];
        let ys: Vec<&[f64]> = vec![ok_y, y];
        assert_eq!(conformal::threshold(&ps, &ys, 0.3), Err(Error::Candidates));
        assert_eq!(conformal::exposure(&ps, &ys, 0.3), Err(Error::Candidates));
    }
    let ps: Vec<&[f64]> = vec![ok_p];
    let ys: Vec<&[f64]> = vec![ok_y, ok_y];
    assert_eq!(conformal::threshold(&ps, &ys, 0.3), Err(Error::Candidates));
    let one: Vec<&[f64]> = vec![ok_p];
    let one_y: Vec<&[f64]> = vec![ok_y];
    for eps in [0.0, 1.0, f64::NAN, -0.5] {
        assert_eq!(conformal::threshold(&one, &one_y, eps), Err(Error::Epsilon));
    }
}

#[test]
fn exposure_and_keep_values() {
    let p: Vec<&[f64]> = vec![&[0.2, 0.9], &[0.5, 0.5, 0.0]];
    let y: Vec<&[f64]> = vec![&[1.0, 1.0], &[1.0, 0.0, 1.0]];
    assert_eq!(
        conformal::exposure(&p, &y, 0.0).unwrap(),
        vec![1.0, 2.0 / 3.0]
    );
    assert_eq!(
        conformal::exposure(&p, &y, 0.5).unwrap(),
        vec![0.5, 1.0 / 3.0]
    );
    assert_eq!(conformal::exposure(&p, &y, 1.0).unwrap(), vec![0.0, 0.0]);
    assert_eq!(conformal::exposure(&p, &y, 1.5), Err(Error::Argument));
    let mut out = [true; 2];
    conformal::keep(&[0.5, 0.25], 0.5, &mut out).unwrap(); // 1 - 0.5 = 0.5 is not above 0.5
    assert_eq!(out, [false, true]);
}

#[test]
fn the_float_pass_is_right_away_from_the_boundary() {
    let mut state: u64 = 99;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..40 {
        let rows: Vec<Vec<f64>> = (0..30)
            .map(|_| (0..6).map(|_| (next() * 1e4).round() / 1e4).collect())
            .collect();
        let labels: Vec<Vec<f64>> = (0..30)
            .map(|_| {
                (0..6)
                    .map(|_| if next() < 0.4 { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let p: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
        let y: Vec<&[f64]> = labels.iter().map(|r| r.as_slice()).collect();
        for eps in [0.05, 0.1, 0.3, 0.6] {
            let t = conformal::threshold(&p, &y, eps).unwrap();
            assert!(!t.exact_fallback && t.feasible);
            // the exact condition holds at the threshold
            let loss = conformal::exposure(&p, &y, t.lambda).unwrap();
            let n = loss.len() as f64;
            let mean = loss.iter().sum::<f64>() / n;
            assert!(n / (n + 1.0) * mean + 1.0 / (n + 1.0) <= eps + 1e-15);
        }
    }
    // a target below 1/(n+1) is infeasible
    let p: Vec<&[f64]> = vec![&[0.5]; 9];
    let y: Vec<&[f64]> = vec![&[1.0]; 9];
    let t = conformal::threshold(&p, &y, 0.09).unwrap();
    assert!(!t.feasible && t.lambda == 1.0);
    assert!(conformal::threshold(&p, &y, 0.1).unwrap().feasible);
}

#[test]
fn risk_floor_values_and_errors() {
    assert_eq!(conformal::risk_floor(0.3, 9, 0.5).unwrap(), 0.3);
    assert_eq!(
        conformal::risk_floor(0.9, 9, 0.5).unwrap(),
        0.5 - 2.0 / 10.0
    );
    assert_eq!(conformal::risk_floor(1.0, 1, 0.75).unwrap(), 0.75 - 1.0);
    assert_eq!(conformal::risk_floor(0.0, 1, 0.5).unwrap(), -0.5);
    assert_eq!(conformal::risk_floor(1.0, 3, 0.5).unwrap(), 0.0);
    // n + 1 is formed exactly, and the difference is rounded once
    assert_eq!(
        conformal::risk_floor(0.5, usize::MAX, 1e-20).unwrap(),
        -9.842021724855045e-20
    );
    assert_eq!(
        conformal::risk_floor(0.5, 9_223_372_036_854_775_807, 1e-20).unwrap(),
        -2.068404344971009e-19
    );
    assert_eq!(conformal::risk_floor(0.3, 0, 0.5), Err(Error::Argument));
    assert_eq!(conformal::risk_floor(-0.1, 9, 0.5), Err(Error::Argument));
    assert_eq!(conformal::risk_floor(1.1, 9, 0.5), Err(Error::Argument));
    assert_eq!(conformal::risk_floor(0.3, 9, 0.0), Err(Error::Epsilon));
    assert_eq!(conformal::risk_floor(0.3, 9, 1.0), Err(Error::Epsilon));
}

#[test]
fn the_certified_risk_floor_is_rounded_down() {
    // 0.2 - 2/101 lies between two floats, and the nearest one is above it
    let near = conformal::risk_floor(1.0, 100, 0.2).unwrap();
    let low = conformal::risk_floor_certified(1.0, 100, 0.2).unwrap();
    assert_eq!(low.to_bits() + 1, near.to_bits());
    // representable values are returned as they are
    assert_eq!(conformal::risk_floor_certified(0.3, 9, 0.5).unwrap(), 0.3);
    assert_eq!(conformal::risk_floor_certified(0.0, 1, 0.5).unwrap(), -0.5);
    let zero = conformal::risk_floor_certified(1.0, 3, 0.5).unwrap();
    assert_eq!(zero.to_bits(), 0.0f64.to_bits());
    assert_eq!(
        conformal::risk_floor_certified(0.3, 0, 0.5),
        Err(Error::Argument)
    );
    assert_eq!(
        conformal::risk_floor_certified(1.1, 9, 0.5),
        Err(Error::Argument)
    );
    assert_eq!(
        conformal::risk_floor_certified(0.3, 9, 1.0),
        Err(Error::Epsilon)
    );
}

#[test]
fn a_certain_dislike_is_not_kept_at_strictness_zero() {
    // the loss at strictness 0 is not the loss of recommending every candidate
    let p: Vec<&[f64]> = vec![&[1.0]; 100];
    let y: Vec<&[f64]> = vec![&[1.0]; 100];
    let at_zero = conformal::exposure(&p, &y, 0.0).unwrap();
    assert!(at_zero.iter().all(|&l| l == 0.0));
    assert_eq!(conformal::lambda_hat(&p, &y, 0.1).unwrap(), 0.0);
    assert_eq!(conformal::risk_floor(0.0, 100, 0.1).unwrap(), 0.0);
    assert!(conformal::risk_floor(1.0, 100, 0.1).unwrap() > 0.08);
}

#[test]
fn the_rounding_bound_in_the_subnormal_range_and_at_overflow() {
    // the exact bound rounded up, as the Python implementation computes it; the subnormal terms
    // 3K eta and 3K D (eta / alpha) are almost the whole bound here: 12 eta plus a little at
    // alpha = 1, so the smallest float not below it is 13 eta
    let tiny = [0.0, 1e-320, 2e-320, 3e-320];
    assert_eq!(risk::cvar_rounding_bound(&tiny, 1.0).unwrap().to_bits(), 13);
    assert_eq!(
        risk::cvar_rounding_bound(&tiny, f64::from_bits(1))
            .unwrap()
            .to_bits(),
        0x11cad
    );
    // the bound may be infinite (and then says nothing), but it is never NaN
    assert_eq!(
        risk::cvar_rounding_bound(&[0.0, f64::MAX / 2.0], f64::from_bits(1)).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn equal_infinite_keys_tie() {
    let inf = f64::INFINITY;
    assert_eq!(
        rankers::lexicographic(&[inf, inf, 0.0, -inf, -inf], &[1.0, 1.0, 0.0, 2.0, 2.0]).unwrap(),
        vec![3, 3, 2, 1, 1]
    );
    // x / tol overflows to inf for both large keys, but their exact cells differ
    assert_eq!(
        rankers::lexicographic_tol(&[1e300, 1.0000001e300, 0.0], &[0.0; 3], 1e-10).unwrap(),
        vec![2, 3, 1]
    );
}

#[test]
fn cvar_ranking_survives_catastrophic_cancellation() {
    // both computed CVaRs round to 0; the exact ones are 1 and 0
    let rows = vec![vec![0.0, 1.0, 0.0], vec![0.5, 0.0, 0.5]];
    let levels = [0.0, 1.0, 1e18];
    assert_eq!(risk::lower_cvar(&levels, &rows[0], 0.5).unwrap(), 0.0);
    assert_eq!(
        rankers::cvar_scores(&levels, &rows, 0.5).unwrap(),
        vec![2, 1]
    );
}

#[test]
fn infinite_keys_tie_with_an_infinite_tolerance() {
    let inf = f64::INFINITY;
    assert_eq!(
        rankers::lexicographic_tol(&[inf, inf, 1.0, -inf], &[0.0; 4], inf).unwrap(),
        vec![3, 3, 2, 1]
    );
}

#[test]
fn rounding_bound_has_no_intermediate_overflow() {
    for k in [2usize, 5, 50] {
        let levels: Vec<f64> = (0..k)
            .map(|i| -4e307 + (i as f64) / ((k - 1) as f64) * 8e307)
            .collect();
        let b = risk::cvar_rounding_bound(&levels, 0.5).unwrap();
        assert!(b.is_finite() && b < 1e-12 * 8e307, "{b}");
    }
}

#[test]
fn signed_zero_keys_tie_and_the_secondary_key_decides() {
    assert_eq!(
        rankers::lexicographic(&[-0.0, 0.0], &[2.0, 1.0]).unwrap(),
        vec![2, 1]
    );
    // the cells of -0.1 and 0.1 are -0.0 and 0.0, which are one cell
    assert_eq!(
        rankers::lexicographic_tol(&[-0.1, 0.1], &[2.0, 1.0], 1.0).unwrap(),
        vec![2, 1]
    );
}

#[test]
fn empty_candidate_sets_follow_the_specification() {
    let none: Vec<&[f64]> = vec![];
    assert_eq!(
        conformal::threshold(&none, &none, 0.5),
        Err(Error::Candidates)
    );
    let empty: Vec<&[f64]> = vec![&[]];
    assert_eq!(
        conformal::threshold(&empty, &empty, 0.5),
        Err(Error::Candidates)
    );
    assert_eq!(
        conformal::exposure(&empty, &empty, 0.5),
        Err(Error::Candidates)
    );
    let mut out: [bool; 0] = [];
    assert_eq!(conformal::keep(&[], 0.5, &mut out), Ok(()));
}

// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! The remaining public functions and every error variant's message.

use tailsvm::{rankers, risk, Error};

const LEVELS: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

#[test]
fn scores_and_simple_summaries() {
    let rows = vec![
        vec![0.0, 0.0, 1.0, 0.0, 0.0],
        vec![0.5, 0.0, 0.0, 0.0, 0.5],
        vec![0.0, 0.25, 0.5, 0.25, 0.0],
    ];
    // equal means of 3; the spread rows have the worse lower tail
    let c = rankers::cvar_scores(&LEVELS, &rows, 0.2).unwrap();
    assert!(c[0] > c[2] && c[2] > c[1]);
    assert_eq!(c, vec![3, 1, 2]);
    let d = rankers::dislike_scores(&LEVELS, &rows, 2.0).unwrap();
    assert_eq!(d, vec![0.0, -0.5, -0.25]);
    assert_eq!(risk::prob_at_most(&LEVELS, &rows[1], 2.0).unwrap(), 0.5);
    assert_eq!(risk::mean(&LEVELS, &rows[2]).unwrap(), 3.0);
    assert_eq!(risk::cvar_order_gap(0.1, 0.5).unwrap(), 0.4);
    assert_eq!(risk::cvar_order_gap(0.1, 0.0), Err(Error::Alpha));
    assert_eq!(risk::cvar_order_gap(f64::NAN, 0.5), Err(Error::Argument));
    assert_eq!(risk::cvar_order_gap(-1.0, 0.5), Err(Error::Argument));
    assert_eq!(
        risk::prob_at_most(&LEVELS, &rows[0], f64::NAN),
        Err(Error::Argument)
    );
    assert!(rankers::cvar_scores(&LEVELS, &[vec![1.0]], 0.2).is_err());
    assert!(rankers::dislike_scores(&LEVELS, &[vec![0.5, 0.6, 0.0, 0.0, 0.0]], 2.0).is_err());
}

#[test]
fn batch_checks_its_arguments() {
    let mut out = vec![0.0; 1];
    let row = [0.2, 0.2, 0.2, 0.2, 0.2];
    assert_eq!(
        risk::lower_cvar_batch(&[], &row, 0.5, &mut out),
        Err(Error::Levels)
    );
    assert_eq!(
        risk::lower_cvar_batch(&LEVELS, &row, 1.5, &mut out),
        Err(Error::Alpha)
    );
    assert_eq!(
        risk::lower_cvar_batch(&LEVELS, &[0.5, 0.6, 0.0, 0.0, 0.0], 0.5, &mut out),
        Err(Error::Probabilities)
    );
    risk::lower_cvar_batch(&LEVELS, &row, 1.0, &mut out).unwrap();
    assert!((out[0] - 3.0).abs() < 1e-12);
}

#[test]
fn every_error_has_a_message() {
    for e in [
        Error::Levels,
        Error::Probabilities,
        Error::Alpha,
        Error::Candidates,
        Error::Epsilon,
        Error::Length,
        Error::Argument,
    ] {
        let text = e.to_string();
        assert!(!text.is_empty());
        let boxed: Box<dyn std::error::Error> = Box::new(e);
        assert_eq!(boxed.to_string(), text);
    }
}

#[test]
fn a_tiny_strict_cvar_gap_is_not_reversed_by_the_mean() {
    let levels = [0.0, 1.0, 2.0];
    let rows = vec![vec![0.5, 0.0, 0.5], vec![0.5 - 2e-13, 0.5 + 2e-13, 0.0]];
    let c0 = risk::lower_cvar(&levels, &rows[0], 0.5).unwrap();
    let c1 = risk::lower_cvar(&levels, &rows[1], 0.5).unwrap();
    assert!(c1 - c0 > 2.0 * risk::cvar_rounding_bound(&levels, 0.5).unwrap());
    assert_eq!(
        rankers::cvar_scores(&levels, &rows, 0.5).unwrap(),
        vec![1, 2]
    );
    // with a grid of spacing 1e-12 the two CVaRs share a cell and the mean decides
    let m: Vec<f64> = rows
        .iter()
        .map(|p| risk::mean(&levels, p).unwrap())
        .collect();
    assert_eq!(
        rankers::lexicographic_tol(&[c0, c1], &m, 1e-12).unwrap(),
        vec![2, 1]
    );
    assert!(rankers::lexicographic_tol(&[c0, c1], &m, 0.0).is_err());
    assert!(rankers::lexicographic(&[f64::NAN], &[0.0]).is_err());
    assert_eq!(
        rankers::lexicographic(&[-0.0, 0.0], &[1.0, 1.0]).unwrap(),
        vec![1, 1]
    );
}

#[test]
fn both_cvar_forms_are_exact_at_the_smallest_scales() {
    let (levels, p, a) = ([0.0, 1e-200], [1e-200, 1.0], 1e-200);
    assert_eq!(risk::lower_cvar(&levels, &p, a).unwrap(), 0.0);
    assert_eq!(risk::lower_cvar_variational(&levels, &p, a).unwrap(), 0.0);
    assert_eq!(
        risk::lower_cvar(&[-1e308, 1e308], &[0.5, 0.5], 0.5),
        Err(Error::Levels)
    );
}

#[test]
fn summaries_stay_in_their_range() {
    let levels = [0.0, 1.0];
    assert!(risk::mean(&levels, &[0.0, 1.0 + 9e-10]).unwrap() <= 1.0);
    assert!(risk::prob_at_most(&levels, &[0.5 + 4e-10, 0.5 + 4e-10], 1.0).unwrap() <= 1.0);
    assert_eq!(risk::mean(&levels, &[-5e-10, 1.0 + 5e-10]).unwrap(), 1.0);
}

#[test]
fn keep_checks_its_input() {
    use tailsvm::conformal;
    let mut out = [false; 3];
    assert!(conformal::keep(&[-0.5, 0.2, 0.3], 1.0, &mut out).is_err());
    assert!(conformal::keep(&[0.5, 0.2], 0.5, &mut out).is_err());
    assert!(conformal::keep(&[0.1, 0.2, 0.3], f64::NAN, &mut out).is_err());
    conformal::keep(&[0.1, 0.6, 0.3], 0.5, &mut out).unwrap();
    assert_eq!(out, [true, false, true]);
}

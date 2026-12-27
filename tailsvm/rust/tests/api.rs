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
    let d = rankers::dislike_scores(&LEVELS, &rows, 2.0).unwrap();
    assert_eq!(d, vec![0.0, -0.5, -0.25]);
    assert_eq!(risk::prob_at_most(&LEVELS, &rows[1], 2.0).unwrap(), 0.5);
    assert_eq!(risk::mean(&LEVELS, &rows[2]).unwrap(), 3.0);
    assert_eq!(risk::cvar_order_gap(0.1, 0.5).unwrap(), 0.4);
    assert_eq!(risk::cvar_order_gap(0.1, 0.0), Err(Error::Alpha));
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
    ] {
        let text = e.to_string();
        assert!(!text.is_empty());
        let boxed: Box<dyn std::error::Error> = Box::new(e);
        assert_eq!(boxed.to_string(), text);
    }
}

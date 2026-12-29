// Copyright 2026 Saad Qacif
// SPDX-License-Identifier: Apache-2.0

//! Numerical core of tailsvm.
//!
//! A predictive distribution is a probability vector over strictly increasing levels
//! `v_1 < ... < v_K`; higher levels are better. The lower-tail conditional value at risk at level
//! `alpha` in (0, 1] is
//!
//! ```text
//! CVaR_alpha = (1/alpha) * sum_j v_j * min(p_j, (alpha - F_{j-1})^+)
//!            = max_c { c - E[(c - X)^+] / alpha }.
//! ```
//!
//! It is `1/alpha`-Lipschitz in the Wasserstein-1 distance with a tight constant. The conformal
//! module computes conformal risk control for recommendation sets exactly. The Python package
//! of the same name holds the models; this crate holds the numerics, checked against the same
//! test vectors.
//!
//! Every function validates its input and returns [`Error`] instead of panicking; the input
//! contract and the floating-point guarantees are in `tailsvm/SPEC.md` of the repository and are
//! the same in the Python and Julia implementations. The batch
//! functions in [`risk`] take distributions as one contiguous row-major slice and write into a
//! caller's buffer, so they allocate nothing; with the `parallel` feature, `lower_cvar_batch_par`
//! splits large batches across threads with rayon.
#![forbid(unsafe_code)]

pub mod conformal;
pub mod rankers;
pub mod risk;

/// Errors returned for invalid input.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Levels are empty, not finite or not strictly increasing, or their spread exceeds half the
    /// largest float.
    Levels,
    /// A row is not a probability vector of the right length.
    Probabilities,
    /// `alpha` is outside (0, 1].
    Alpha,
    /// Mismatched or empty candidate sets, or values outside their range.
    Candidates,
    /// `epsilon` is outside (0, 1).
    Epsilon,
    /// Two inputs that must have the same length do not, or a batch is not whole rows.
    Length,
    /// A scalar argument is NaN or outside its range.
    Argument,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            Error::Levels => {
                "levels must be finite, strictly increasing and non-empty, with a spread of at most half the largest float"
            }
            Error::Probabilities => "each row must be a probability vector over the levels",
            Error::Alpha => "alpha must lie in (0, 1]",
            Error::Candidates => "candidate sets must match and lie in range",
            Error::Epsilon => "epsilon must lie in (0, 1)",
            Error::Length => "inputs must have matching lengths",
            Error::Argument => "a scalar argument is NaN or out of range",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for Error {}

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;

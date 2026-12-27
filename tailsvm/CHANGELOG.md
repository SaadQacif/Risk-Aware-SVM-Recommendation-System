# Changelog

## Unreleased

### Fixed

`lower_cvar` in Python lost a first probability far smaller than the next one, because it formed
$`F_{j-1}`$ as `cumsum(P) - P`: a mass of `1e-200` next to a mass of almost 1 gave a CVaR of 1
instead of 0. It also underflowed when $`\alpha`$ was near the smallest float. Both errors are in
0.1.0 and are fixed in Python, Rust and Julia; the cases are in the shared test vectors.

Levels that are not finite, probabilities that are NaN and an empty calibration set are now
rejected with an error instead of producing NaN or a silent default.

### Changed

`ThresholdSVM`, `OrdinalSVM` and `CVaRSVM` are scikit-learn estimators. `predict` of the ordinal
models now returns the most probable label; the mean, which `predict` returned in 0.1.0, is
`predict_mean`. The seed argument is now `random_state`. The calibration folds are stratified by
label, so fits differ slightly from 0.1.0. The raw per-threshold decision values are
`ThresholdSVM.threshold_scores` and the shared score is `OrdinalSVM.score_values`. scikit-learn
1.6 or later is required.

### Added

`CVaRSVM` returns the dual multipliers and a certificate: a duality gap that bounds the
suboptimality of the returned weights, and the residual of every optimality condition. It warns
when the gap exceeds `tol`. `ConformalRiskControl.feasible_` reports whether the target can be met.
`fit` takes `groups` for grouped calibration folds, `predict_cvar` gives the CVaR of each
prediction, and `convergence_` records each fit's optimiser diagnostics. The theory behind these
is in Sections 8 to 11 of [docs/theory.md](../docs/theory.md).

## 0.1.0

First release: the threshold and ordinal SVMs, the CVaR-SVM, the tail-risk rankers, conformal risk
control and the dataset readers in Python, with the numerical core in Rust and Julia.

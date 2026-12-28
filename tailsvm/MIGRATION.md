# Migrating from 0.1 to 0.2

Version 0.2.0 changes some results and some names. This page lists every change that can break
code written for 0.1.0, with what to write instead. The full list of changes is in
[`CHANGELOG.md`](CHANGELOG.md).

## Python

`ThresholdSVM`, `OrdinalSVM` and `CVaRSVM` are now scikit-learn estimators. `predict` of the two
ordinal models returns the most probable label, as for any scikit-learn classifier; the mean of the
predictive distribution, which `predict` returned in 0.1.0, is now `predict_mean`. The argument
`seed` is now `random_state`. The calibration folds are stratified by label, or kept by group
when `fit` is given `groups`, so fitted models differ slightly from those of 0.1.0 with the same
seed. The ordered labels are in `classes_`, and `levels_` remains as the same array.
`OrdinalSVM.score`, which returned the shared ordinal score, is now `OrdinalSVM.score_values`,
because `score` is scikit-learn's accuracy method. `ThresholdSVM.exceedance` is unchanged, and
`ThresholdSVM.threshold_scores` adds the raw decision values.

`score(..., by="cvar")` and `lexicographic` return integer dense ranks (`int64`, from 1) instead
of floats, and two CVaR values tie only when they are equal. In 0.1.0 they tied when they agreed
to 12 decimals, which could reverse a strict CVaR order through the tie-break. Approximate ties on an
explicit grid are available as `score(..., by="cvar", tie_tol=t)`, with the guarantee stated in
`lexicographic`. Rankings of distributions whose CVaRs differ by less than about $`10^{-12}`$
change.

`ConformalRiskControl` decides the risk condition in exact rational arithmetic. At targets on a
floating point boundary, 0.1.0 could choose another threshold: on 812 such targets in the study of
Section 11 of the theory it chose a smaller, more permissive one 307 times and a larger one 11
times. Away from boundaries the result is unchanged, and `exact_fallback_` says when the exact
search was needed. `keep` and `exposure` validate their inputs and raise `NotFittedError` before `fit`.

`CVaRSVM` no longer calls its float residuals a certificate: they are `diagnostics_`, and the
proof is `certify(X, y)`, which returns an `ExactCertificate`. `objective_` is now the primal
value at the returned weights, computed from the hinge losses, rather than the solver's reported
value; `rho_` and `dual_coef_` are new.

Inputs are checked more strictly. Levels must be finite, strictly increasing and spread over at
most half the largest float; probability rows may be off by at most $`10^{-9}`$ and are then
normalised; NaN keys, NaN thresholds, negative errors in `cvar_order_gap`, a negative `k` in `rank`
and an empty calibration set raise `ValueError` where 0.1.0 returned NaN, a silent default or a
wrong value. The lowest supported versions are Python 3.11, NumPy 1.26, SciPy 1.11 and
scikit-learn 1.6.

## Rust

`rankers::lexicographic` and `rankers::cvar_scores` return `Vec<usize>` dense ranks instead of
`Vec<f64>`, and `lexicographic` returns a `Result`, because NaN keys are now an error;
`lexicographic_tol` gives approximate ties. `conformal::risk_floor` returns `Result<f64, Error>`.
`Error` has two new variants, `Length` and `Argument`, so a `match` on it needs an arm for them.
`conformal::threshold` returns the threshold with `feasible` and `exact_fallback`, and
`conformal::lambda_hat` keeps its signature. `risk::lower_cvar_batch`, `lower_cvar_batch_par`
(feature `parallel`), `cvar_rounding_bound` and `conformal::keep` are new. The minimum supported
Rust version is 1.87.

## Julia

The Julia package is not registered and is not released in 0.2.0; it stays in the repository
as the reference implementation. `lexicographic` now returns integer ranks and takes `tol` as a
keyword, `threshold` and `keep` are new, and every function keeps the number type of its
arguments, so exact `Rational{BigInt}` inputs give exact results.

# Mathematical guarantees and implementation traceability

Each row links a result of [`docs/theory.md`](../docs/theory.md) to what it assumes, the code that
relies on it, the tests that check it, and what lies outside it. The contract that the three
implementations share is [`SPEC.md`](SPEC.md). A guarantee stated for floating point holds for the
inputs as converted to the type of the computation (binary64 in Python and Rust, `working_type` in
Julia). Input validation covers the assumptions that can be decided from the input itself, such as
valid levels, probability rows and parameter ranges, and refuses an input that violates them with an
error. Statistical assumptions, such as the exchangeability of users or ratings missing at random,
cannot in general be verified by input validation; they are stated in the table and their
justification rests with the application.

| result | assumptions | code | tests | outside its scope |
| --- | --- | --- | --- | --- |
| Theorem 1, the three closed forms of $`\mathrm{CVaR}_\alpha`$ | levels strictly increasing, $`\alpha \in (0, 1]`$, a probability row | `lower_cvar`, `lower_cvar_variational`, `lower_cvar_exact` (Python); the same names in Rust and Julia | `test_risk.py`, `test_contracts.py`, `_brute.py` (brute force), `vectors.json` in all three languages | rows that do not sum to one within $`\tau`$ (Section 2 of the SPEC) |
| Theorem 2 and Corollary 3, the $`1/\alpha`$ Lipschitz bound and the order gap | as Theorem 1, two rows on the same levels | `wasserstein1`, `cvar_order_gap` | `test_properties.py`, `test_metamorphic.py`, Rust `properties.rs`, Julia "Theorem 2 is tight" | a ranking from predicted distributions whose $`W_1`$ error is not bounded |
| Proposition 4, the CVaR bounds the dislike probability | as Theorem 1 | `prob_at_most` | `test_risk.py`, `test_oracle.py` | none in the code; it is a statement about the exact values |
| Proposition 8, the stochastic order in common-shape location families | predictive distributions that are shifts of one shape, with thresholds and scale shared by all items | the rankers of `tailsvm.rankers` on the output of `OrdinalSVM`, whose distributions form such a family | the study's `tests/test_theory.py`, for logistic and normal shapes | families whose shape changes across items, including single-index models whose scale depends on the score |
| Proposition 9, Theorem 7, Propositions 12 and 20, conformal risk control | exchangeable users given the training data, a loss bounded by 1, $`\varepsilon \in (0, 1)`$; for `risk_floor` also jumps of the mean loss of at most $`1/(n+1)`$, which distinct computed scores $`\mathrm{fl}(1 - p)`$ of the disliked candidates give | `ConformalRiskControl`, `threshold`, `keep`, `exposure`, `risk_floor` in all three languages; in Julia each score in its user's own type, held exactly | `test_conformal.py` (exact enumeration), Rust `parity.rs` and `contracts.rs`, Julia "conformal threshold" and "calibration and keep use the same scores" for every mixture of types | users who are not exchangeable; the catalogue risk when users choose what to rate, which the observed loss does not identify (theory, Section 6; REPORT, Section 3.5) |
| Lemma 13 to Theorem 17, the CVaR-SVM and its dual | labels in $`\lbrace -1, +1 \rbrace`$, $`C \gt 0`$ finite after conversion, $`\alpha \in (0, 1]`$ | `CVaRSVM`, `upper_cvar` | `test_cvar_svm.py`, `test_certificate.py` | the solver's own accuracy, which `diagnostics_` reports and does not prove |
| Theorem 19, the rounding error of the CVaR kernel | IEEE binary16, 32 or 64 with round to nearest and gradual underflow; accepted levels and row; the bound is the spread when $`3Ku \ge 1`$ | `cvar_rounding_bound` in all three languages; the CVaR ranker | `test_oracle.py` (rational oracle), `test_adversarial.py`, `test_regressions.py`, Rust `contracts.rs`, Julia "rounding bound" and "one working type" for every mixture of types | fused multiply and add, other rounding modes, a `BigFloat` precision changed between the CVaR and its bound |
| Remark after Theorem 19, `BigFloat` | MPFR with round to nearest; the constant 8 on the $`\eta`$ terms | Julia `cvar_rounding_bound(levels, α, BigFloat)`, rounded upwards | Julia "fourth audit", at 20 and 256 bits | precisions below 11 bits, which the functions that check a row refuse (Julia "working types below Float16 precision are refused") |
| Corollary of Theorem 19, ranking in floating point | the bound of Theorem 19; for the grid, the margin $`M`$ of its proof, an explicit inequality with no term neglected | `cvar_rank`, `score(by="cvar")` (Python), `cvar_scores` (Rust) | `test_rankers.py`, `test_exact_internals.py`, `CVAR_RANK` vectors in Python and Rust | a positive `tie_tol`, which ranks the computed values on a grid |
| Proposition 21, the exact certificate | float64 data, weights and multipliers read at their exact values; $`\alpha`$ and $`C`$ checked after conversion | `certify_exact`, `CVaRSVM.certify` | `test_certificate_exact.py`, `test_certificate.py`, `test_adversarial.py` | inputs given in a wider type, which are certified at their float64 values |
| Proposition 22, the other summaries | as Theorem 19 | `mean`, `prob_at_most`, `wasserstein1`; the shortcut of the CVaR ranker | `test_oracle.py` | none beyond Theorem 19 |

A row that names Python alone describes a part that exists only there (SPEC, Section 3). The
rows that name three languages are also checked against the shared vectors in
[`testdata/vectors.json`](testdata/vectors.json), whose expected values are computed in exact rational
arithmetic by [`scripts/make_vectors.py`](scripts/make_vectors.py).

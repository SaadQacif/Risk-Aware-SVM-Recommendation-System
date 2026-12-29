# tailsvm

The numerical core of tailsvm: the lower-tail conditional value at risk of a discrete
distribution by two closed forms with a proved floating point error bound, the Wasserstein-1
distance, CVaR ranking with exact ties, dislike scores, and the conformal risk control threshold
decided in exact rational arithmetic. Batches of distributions are processed without allocating,
and in parallel with the `parallel` feature. The models live in the Python package of the same
name; this crate is checked against the same exact rational test vectors and gives the same
bits as the Python code.

```toml
[dependencies]
tailsvm = "0.2.2"          # features = ["parallel"] adds rayon for lower_cvar_batch_par
```

```rust
use tailsvm::{conformal, rankers, risk};

let levels = [1.0, 2.0, 3.0, 4.0, 5.0];
let p = [0.1, 0.1, 0.2, 0.3, 0.3];
// mean of the worst 20% of outcomes: (0.1 * 1 + 0.1 * 2) / 0.2
assert_eq!(risk::lower_cvar(&levels, &p, 0.2)?, 1.5);
// the computed value is within this bound of the exact one (Theorem 19 of the theory)
assert!(risk::cvar_rounding_bound(&levels, 0.2)? < 1e-14);

// rank distributions by CVaR, then by the mean among exact ties (1 is the lowest)
let rows = vec![p.to_vec(), vec![0.0, 0.2, 0.2, 0.3, 0.3]];
assert_eq!(rankers::cvar_scores(&levels, &rows, 0.2)?, vec![1, 2]);

// conformal risk control: dislike probabilities and dislike labels of each user's candidates
let p_bad: Vec<&[f64]> = vec![&[0.9, 0.1], &[0.2, 0.7], &[0.4, 0.05]];
let y_bad: Vec<&[f64]> = vec![&[1.0, 0.0], &[0.0, 1.0], &[1.0, 0.0]];
let t = conformal::threshold(&p_bad, &y_bad, 0.4)?;
assert!(t.feasible);
let mut keep = [false; 2];
conformal::keep(&[0.3, 0.8], t.lambda, &mut keep)?;
# Ok::<(), tailsvm::Error>(())
```

The mathematics is in
[docs/theory.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/docs/theory.md),
the contract shared with the Python and Julia implementations in
[SPEC.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/SPEC.md),
the measurements in
[BENCHMARKS.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/BENCHMARKS.md),
and the changes in
[CHANGELOG.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/CHANGELOG.md).
The minimum supported Rust version is 1.87.

Copyright 2026 Saad Qacif. The crate is licensed under the
[Apache License 2.0](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/rust/LICENSE).
Whoever redistributes it or code derived from it must include the licence, keep the copyright
lines of the source files and the credit in
[NOTICE](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/rust/NOTICE),
and state in each file they changed that they changed it. Versions 0.2.0 and 0.2.1 stay available
under the MIT licence.

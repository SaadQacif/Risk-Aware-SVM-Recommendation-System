# tailsvm

[![PyPI](https://img.shields.io/pypi/v/tailsvm?label=PyPI&logo=pypi&logoColor=white)](https://pypi.org/project/tailsvm/)
[![crates.io](https://img.shields.io/crates/v/tailsvm?label=crates.io&logo=rust)](https://crates.io/crates/tailsvm)

Risk-aware support vector machines in Python, with the numerical core in Rust and Julia. The library
provides the models and methods of the study in this repository in a form independent of its
datasets: ordinal SVMs that return calibrated predictive distributions over ordered labels, a linear
SVM that minimises the conditional value at risk of its hinge losses, rankers built on the lower
tail of a distribution, and conformal risk control for recommendation sets with an exact threshold
and a lower bound. It ships no data and downloads nothing.

## Mathematical foundations and library capabilities

A predictive distribution is a probability vector $`p`$ over levels $`v_1 \lt \dots \lt v_K`$,
with $`F_j = p_1 + \dots + p_j`$. The lower-tail conditional value at risk at level
$`\alpha \in (0, 1]`$ has three closed forms, the last from [Rockafellar and Uryasev (2000)](https://doi.org/10.21314/JOR.2000.038),

```math
\mathrm{CVaR}_\alpha = \frac{1}{\alpha} \sum_{j=1}^{K} v_j \min\bigl(p_j, (\alpha - F_{j-1})^{+}\bigr) = v_K - \frac{1}{\alpha} \int_{v_1}^{v_K} \min\bigl(F(x), \alpha\bigr) \, dx = \max_{c} \Bigl\lbrace c - \frac{1}{\alpha} \mathbb{E}\bigl[(c - X)^{+}\bigr] \Bigr\rbrace ,
```

and it is $`1/\alpha`$-Lipschitz in the Wasserstein-1 distance, with a constant that cannot be
improved. The proofs are in [docs/theory.md](../docs/theory.md); `tailsvm.risk` implements the
forms, an exact rational reference and $`W_1`$.

`ThresholdSVM` fits one linear SVM with the squared hinge loss for each event $`y \gt v_t`$
([Frank and Hall 2001](https://doi.org/10.1007/3-540-44795-4_13)), maps each score to a probability with [Platt's](https://ei.is.mpg.de/publications/974) sigmoid fitted on cross-fitted
decision values, and sorts the
$`K - 1`$ estimates into a monotone sequence ([Chernozhukov et al. 2009](https://doi.org/10.1093/biomet/asp030)), which never increases a convex error summed over
thresholds. `OrdinalSVM` learns one score shared by all thresholds (after [Chu and Keerthi 2007](https://doi.org/10.1162/neco.2007.19.3.792)) with a
cumulative-logit calibration. Both take an optional featurizer, refitted on the fitting part of
every calibration fold, so no calibration label reaches the features of the model it calibrates.

`CVaRSVM` solves, for labels $`y_i \in \lbrace -1, +1 \rbrace`$ and hinge losses
$`\ell_i = (1 - y_i (w^{\top} x_i + b))^{+}`$,

```math
\min_{w, b} \; \frac{1}{2} \lVert w \rVert^2 + C \, \mathrm{CVaR}^{\uparrow}_\alpha(\ell_1, \dots, \ell_n), \qquad \mathrm{CVaR}^{\uparrow}_\alpha(\ell) = \min_{c} \Bigl\lbrace c + \frac{1}{\alpha n} \sum_{i=1}^{n} (\ell_i - c)^{+} \Bigr\rbrace ,
```

where the upper-tail CVaR is the mean of the largest $`\alpha`$-fraction of the losses. At
$`\alpha = 1`$ it is the soft-margin SVM with penalty $`C/n`$. For $`\alpha \lt 1`$ it is a
$`\nu`$-SVM ([Schölkopf et al. 2000](https://doi.org/10.1162/089976600300015565)) with
$`\nu = \alpha`$ whose margin parameter is capped at 1
([Takeda and Sugiyama 2008](https://doi.org/10.1145/1390156.1390289) relate the $`\nu`$-SVM to CVaR
minimisation), and the tests check the three regimes that follow: the $`\nu`$-SVM solution when the
cap does not bind, the soft-margin SVM with penalty $`C / (\alpha n)`$ when it does, and $`w = 0`$
when $`\alpha`$ is small relative to the share of misclassified observations under a linear decision
rule. Every fit returns the dual multipliers and floating-point diagnostics of the optimality
conditions; floating-point diagnostics do not constitute rigorous optimality certificates. `certify`
checks a fit in exact rational arithmetic and returns proved lower and upper bounds on the optimal
objective and a bound on the distance of the returned weights to the optimal ones, independently of
solver convergence diagnostics. The certificate bounds the weight-vector error but does not
establish an intercept-error bound. The dual, the optimality conditions, uniqueness, the exact
condition for $`w = 0`$ and the relation to the soft-margin SVM and the $`\nu`$-SVM are proved in
[Section 10 of the theory](../docs/theory.md#10-support-vector-classification-by-regularised-cvar-minimisation).

`tailsvm.rankers` scores items by the mean, by $`\mathrm{CVaR}_\alpha`$ in lexicographic order with
the mean (so a tie-break never reverses a strict CVaR order), by the dislike probability, which
minimises the expected number of dislikes in a top-$`k`$ list, and by a penalised mean. If the
distributions form a common-shape location family, shifts of one shape with shared thresholds and
scale, all of these preserve the stochastic order of the items, with possible ties of the dislike
probability at degenerate cuts, so none of them reverses the ranking by the mean.

`ConformalRiskControl` ([Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)) keeps, for each user, the candidates with $`1 - p_{ij} \gt \lambda`$ and
controls the loss $`L_i(\lambda) = \frac{1}{m_i} \sum_j \mathbf{1}\lbrace 1 - p_{ij} \gt \lambda \rbrace \, y_{ij}`$,
disliked kept candidates per candidate, by

```math
\hat\lambda = \inf \Bigl\lbrace \lambda \in [0, 1] : \frac{n}{n+1} \cdot \frac{1}{n} \sum_{i=1}^{n} L_i(\lambda) + \frac{1}{n+1} \le \varepsilon \Bigr\rbrace ,
```

which gives $`\mathbb{E}[L_{n+1}(\hat\lambda)] \le \varepsilon`$ for exchangeable users. The mean
loss jumps only at the values $`1 - p_{ij}`$ of disliked candidates, so the infimum is computed
exactly. When every jump of the mean loss over the $`n + 1`$ users is at most $`1/(n+1)`$,
$`\mathbb{E}[L_{n+1}(\hat\lambda)] \ge \mathbb{E}[\min\lbrace \bar R(0), \varepsilon - 2/(n+1) \rbrace]`$,
with $`\bar R(0)`$ the mean loss evaluated at $`\lambda = 0`$, where a candidate with $`p_{ij} = 1`$
is not kept. `risk_floor` evaluates this bound exactly and rounds it once, to the nearest float or,
with `certified=True`, downwards, so that the returned number is itself a lower bound. The guarantee
covers the observed loss only: `observed_minus_catalogue` gives the exact gap to the catalogue risk
when candidates are not a uniform sample of the catalogue. When $`\varepsilon \lt 1/(n+1)`$ no
threshold qualifies, nothing is recommended and `feasible_` is false; ties and boundary scores are
treated in [Section 9 of the theory](../docs/theory.md#9-edge-cases-of-conformal-risk-control).
[Section 11](../docs/theory.md#11-exact-and-floating-point-guarantees) separates the guarantees that
hold in exact arithmetic from those that hold in floating point, and
[Section 12](../docs/theory.md#12-theoretical-contributions-and-relationship-to-prior-work)
identifies which results are known, which are adapted and which are derived in this work.

`tailsvm.datasets` reads [MovieLens 100K](https://doi.org/10.1145/2827872), [Jester dataset 1](https://doi.org/10.1023/A:1011419012209) and [Coat](https://proceedings.mlr.press/v48/schnabel16.html) from copies the user has
downloaded, and gives each one's source, terms and citation.

## Usage examples

```python
from sklearn.model_selection import GridSearchCV
from tailsvm import ConformalRiskControl, ThresholdSVM, rank

model = ThresholdSVM(C=0.1).fit(X_train, y_train, groups=users_train)  # y in {1, ..., 5}
P = model.predict_proba(X_candidates)  # one distribution over model.classes_ per row
mean, cvar = model.predict_mean(X_candidates), model.predict_cvar(X_candidates, alpha=0.2)
top = rank(model.classes_, P, k=10, by="cvar", alpha=0.2)  # indices of the top ten

search = GridSearchCV(ThresholdSVM(), {"C": [0.01, 0.1, 1.0]}, scoring="neg_log_loss")

crc = ConformalRiskControl(epsilon=0.1).fit(p_bad_cal, y_bad_cal)
kept = crc.keep(p_bad_new)  # boolean masks per user
```

The three estimators pass scikit-learn's estimator checks, so they work in pipelines, model
selection and `clone`. `predict` returns the most probable label, `predict_mean` the mean of the
predictive distribution and `predict_cvar` its lower-tail CVaR. With `groups`, the calibration folds
keep each group, for example each user, in one fold; otherwise they are stratified by label. Dense
and sparse (CSR) inputs are accepted, and each fit records its optimiser's diagnostics in
`convergence_` (`diagnostics_` for `CVaRSVM`).

## Install and test

The Python package installs from PyPI and the Rust crate from crates.io,

```bash
pip install tailsvm==0.2.3                # pip install "tailsvm[cvar]==0.2.3" adds CVXPY for CVaRSVM
cargo add tailsvm@0.2.3
```

and the same wheel is attached to each GitHub release. [RELEASING.md](RELEASING.md) gives the
release steps, and the packages' own READMEs give a minimal example each
([Python](python/README.md), [Rust](rust/README.md)). From a clone of this repository:

```bash
pip install "tailsvm/python[dev]"          # Python 3.11 or later; [cvar] adds cvxpy for CVaRSVM
pytest tailsvm/python
cargo test --manifest-path tailsvm/rust/Cargo.toml
julia --project=tailsvm/julia -e 'using Pkg; Pkg.test()'
```

The three implementations are checked against the same vectors in [`tailsvm/testdata`](testdata), made by
[`tailsvm/scripts/make_vectors.py`](scripts/make_vectors.py) from exact rational arithmetic and synthetic inputs. Every test
uses synthetic data.

[Continuous integration](../.github/workflows/ci.yml) runs the Python tests on Linux, Windows and
macOS with Python 3.11, 3.12 and 3.13 and once at the lowest supported dependency versions, the
Rust tests on the three systems and at Rust 1.87, and the Julia tests on the three systems with
Julia 1.10 and the current release. It also checks types with mypy, holds line coverage above 90%
in Python and Rust, scans the resolved dependencies for known vulnerabilities, installs and tests
the built archives outside the repository, fuzzes each Rust entry point for a minute, runs timing
gates that catch a structural slowdown and audits the workflows, with every action pinned to a
commit. The [release workflow](../.github/workflows/release.yml) builds the release files from a
tag, tests them, writes their checksums and attests their build provenance once the repository is
public, with a bill of materials for each package; the wheel, the source archive and the crate it
builds are reproducible byte for byte.

## Languages and benchmarks

Python holds the models and the scikit-learn interface, Rust a validated, allocation-free core for
large batches, and Julia a generic core that runs in exact rational arithmetic and serves as the
reference. Julia computes in `Float16`, `Float32`, `Float64`, `BigFloat` and `Rational{BigInt}`, and
converts integers to one of these types; a `BigFloat` precision below the 11 bits of `Float16` is
refused (SPEC, Section 5), and the rounding guarantees hold under the arithmetic assumptions of
Theorem 19. [BENCHMARKS.md](BENCHMARKS.md) gives the measurements and the reasons for this split,
and [CHANGELOG.md](CHANGELOG.md) lists the changes since 0.1.0. The contract that the three
implementations share is [SPEC.md](SPEC.md), each guarantee is linked to its assumptions, code and
tests in [TRACEABILITY.md](TRACEABILITY.md), and [TESTING.md](TESTING.md) describes the test layers
and the mutation results, with the reason for every surviving mutant.

## Technical documentation

[SPEC.md](SPEC.md) is the contract that the three implementations share: inputs, outputs, order and
ties, arithmetic, errors and guarantees. [TESTING.md](TESTING.md) describes the tests and the
mutation testing, [MIGRATION.md](MIGRATION.md) the upgrade from 0.1,
[COMPATIBILITY.md](COMPATIBILITY.md) the versioning policy and supported platforms, and
[python/API.md](python/API.md) the Python API of this version. [FINANCE.md](FINANCE.md) examines the
applicability of the library's mathematical guarantees to quantitative finance. Contributions follow
[CONTRIBUTING.md](CONTRIBUTING.md), and security reports [SECURITY.md](../SECURITY.md); the
repository can be cited with [CITATION.cff](../CITATION.cff). [docs/AUDIT.md](../docs/AUDIT.md)
records the scope of the reviews and the questions that remain open.

## Data and licence

The code is licensed under the [Apache License 2.0](../LICENSE), copyright 2026 Saad Qacif. A
project that redistributes tailsvm or code derived from it must include a copy of the licence, keep
the copyright lines of the source files, keep the credit in [NOTICE](../NOTICE) readable in what it
distributes, and state in each file it changed that the file was changed; it may add its own
copyright for its changes. The wheel, the source archive, the crate and the Julia package each
carry both files. Versions up to 0.2.1 were released under the MIT licence and stay available
under it.

The datasets that `tailsvm.datasets` reads keep their own terms: MovieLens 100K is for research use
and may not be redistributed without permission, Jester is free for research use with a citation,
and Coat is CC BY-NC 4.0.

## References

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). *ICLR 2024*.

Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2009). [Improving point and interval estimators of monotone functions by rearrangement](https://doi.org/10.1093/biomet/asp030). *Biometrika* 96(3), 559-575.

Chu, W. and Keerthi, S. S. (2007). [Support vector ordinal regression](https://doi.org/10.1162/neco.2007.19.3.792). *Neural Computation* 19(3), 792-815.

Frank, E. and Hall, M. (2001). [A simple approach to ordinal classification](https://doi.org/10.1007/3-540-44795-4_13). *ECML 2001*, 145-156.

Goldberg, K., Roeder, T., Gupta, D. and Perkins, C. (2001). [Eigentaste: a constant time collaborative filtering algorithm](https://doi.org/10.1023/A:1011419012209). *Information Retrieval* 4(2), 133-151.

Harper, F. M. and Konstan, J. A. (2015). [The MovieLens datasets: history and context](https://doi.org/10.1145/2827872). *ACM Transactions on Interactive Intelligent Systems* 5(4), 1-19.

Platt, J. C. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In [*Advances in Large Margin Classifiers*](https://ei.is.mpg.de/publications/974), MIT Press.

Rockafellar, R. T. and Uryasev, S. (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *Journal of Risk* 2(3), 21-41.

Schnabel, T., Swaminathan, A., Singh, A., Chandak, N. and Joachims, T. (2016). [Recommendations as treatments: debiasing learning and evaluation](https://proceedings.mlr.press/v48/schnabel16.html). *ICML 2016*.

Schölkopf, B., Smola, A. J., Williamson, R. C. and Bartlett, P. L. (2000). [New support vector algorithms](https://doi.org/10.1162/089976600300015565). *Neural Computation* 12(5), 1207-1245.

Takeda, A. and Sugiyama, M. (2008). [ν-support vector machine as conditional value-at-risk minimization](https://doi.org/10.1145/1390156.1390289). *ICML 2008*, 1056-1063.

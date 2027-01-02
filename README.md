# Risk-Aware SVM Recommendation

[![ci](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/actions/workflows/ci.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.x-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-Ruff-D7FF64?logo=ruff&logoColor=D7FF64)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![tailsvm 0.2.3](https://img.shields.io/badge/tailsvm-0.2.3-2F6F9F)](tailsvm/README.md)
[![PyPI](https://img.shields.io/pypi/v/tailsvm?label=PyPI&logo=pypi&logoColor=white)](https://pypi.org/project/tailsvm/)
[![crates.io](https://img.shields.io/crates/v/tailsvm?label=crates.io&logo=rust)](https://crates.io/crates/tailsvm)
![Rust](https://img.shields.io/badge/Rust-stable-000000?logo=rust&logoColor=white)
![Julia 1.10 | 1](https://img.shields.io/badge/Julia-1.10%20%7C%201-9558B2?logo=julia&logoColor=white)

A research framework for risk-sensitive ordinal learning, lower-tail distributional ranking and
finite-sample risk control. The project combines mathematical analysis, preregistered empirical
evaluation and a cross-language numerical library with certified computational guarantees.

The empirical study asks whether ranking by the lower tail of a predicted rating distribution
reduces the share of disliked items in a recommendation list. It evaluates ordinal support vector
machines on MovieLens 100K, Jester and Coat under two preregistrations, with proofs of the results
it relies on and a controlled synthetic benchmark with known ground-truth distributions.

![Two films with the same mean rating: as alpha falls from 1 to 0.2, their lower-tail CVaRs separate](docs/figures/cvar_sweep.gif)

**Illustrative comparison of expectation and lower-tail CVaR.** The two films have the same mean
rating, 3.0. The dark bars are the worst $`\alpha`$-fraction of each film's rating distribution, and
$`\mathrm{CVaR}_\alpha`$ is their average. As $`\alpha`$ falls from 1 to 0.2, the steady film's CVaR
falls only to 2.4 while the polarising film's drops to 1.0, so a ranking by CVaR separates two films
that a ranking by the mean leaves tied.

**Principal empirical findings.** A threshold
([Frank-Hall](https://doi.org/10.1007/3-540-44795-4_13)) SVM achieves the lowest log loss among the
four distributional models evaluated, though not the lowest calibration error for a dislike. Ranking
by its $`\mathrm{CVaR}_\alpha`$ does not provide a statistically supported reduction of the share of
disliked items in a top-10 list: the change is $`+0.0002`$ (95% CI $`[-0.0012, +0.0017]`$) at a cost
of $`0.0038`$ in NDCG@10. Two mechanisms explain this result. Any model whose predicted
distributions are shifts of one shape ranks by CVaR exactly as it ranks by the mean, so three of the
four models cannot generate rankings distinct from expectation-based ranking under the stated
structural assumptions. For the threshold SVM, the attainable gain is small and tail estimation
error prevents the model from recovering it consistently: in a controlled synthetic benchmark with
known ground-truth distributions, the best possible list lowers the true dislike share of a top-10
list from 1.76% under mean ranking to 1.59%, while the SVM's CVaR rankings give no consistent
improvement on its own mean ranking. On Jester, where every candidate joke is rated, the empirical
risk of conformal risk control is consistent with its theoretical guarantee under exchangeability:
the number of disliked recommended jokes per candidate joke is $`0.0496`$ for a target of $`0.05`$;
among the jokes it keeps, 12% are disliked, against a base rate of 28.5%. The synthetic benchmark
quantifies by how much the catalogue risk exceeds the target when users choose what to rate, and on
Coat, where users also rated coats picked at random, the same rule calibrated on the coats users
chose exceeds a 0.15 target on random coats by 15%.

The complete research report is [docs/REPORT.md](docs/REPORT.md). The proofs are in
[docs/theory.md](docs/theory.md), the preregistrations in [PREREGISTRATION.md](PREREGISTRATION.md)
and [docs/PREREGISTRATION_COAT.md](docs/PREREGISTRATION_COAT.md), and the manuscript in
[paper/main.pdf](paper/main.pdf).

## Methodology

A threshold SVM is trained for each event $`r > k`$, its scores are turned into probabilities by
[Platt scaling](https://ei.is.mpg.de/publications/974) fitted on held-out folds, and the four probabilities are sorted so that they form a
valid distribution over the five rating levels. That distribution is used twice: to rank items by
a risk measure instead of the mean, and to choose recommendation sets in which conformal risk
control bounds the number of disliked recommended items per candidate item.

```mermaid
flowchart TB
  A["ratings (user, item, 1 to 5)"] --> B["threshold SVMs, one per event r > k"]
  B --> C["cross-fitted Platt scaling and rearrangement"]
  C --> D["predicted distribution of the rating"]
  D --> E["rank by CVaR or by the mean"]
  D --> F["conformal sets with a bound on dislikes per candidate"]
```

The study tests whether a learned model recovers differences in distributional shape such as the one
illustrated above from real ratings, and whether ranking on them reduces the share of disliked films
in a top-10 list.

## Results

The preregistered tests pool the five official MovieLens test folds with one unit per user and
are [Holm](https://www.jstor.org/stable/4615733)-corrected ([`results/main.md`](results/main.md)); H3 uses the Jester test users ([`results/jester_test.md`](results/jester_test.md))
and H4 the Coat users ([`results/coat.md`](results/coat.md), preregistered in [`docs/PREREGISTRATION_COAT.md`](docs/PREREGISTRATION_COAT.md)).

| hypothesis | result | estimate (95% CI) | verdict |
|---|---|---|---|
| H1: the SVM's dislike probability is no worse than the ordinal logit's (Brier, margin 0.002) | SVM better | -0.0049 [-0.0058, -0.0041] | holds |
| H1: no worse than MF with Gaussian noise | SVM worse | +0.0013 [+0.0003, +0.0024] | fails |
| H2: CVaR ranking lowers bad-hit@10 | no change | +0.0002 [-0.0012, +0.0017] | fails |
| H2: at an NDCG@10 cost under 0.01 | cost 0.0038 | -0.0038 [-0.0058, -0.0019] | holds |
| H3: conformal risk control meets targets 0.05, 0.10, 0.15 on Jester | 0.0496, 0.0996, 0.1497 | Monte Carlo SE at most 0.0001 | holds |
| H4a: the same on Coat, calibrated and evaluated on random coats | 0.0436, 0.0939, 0.1439 | Monte Carlo SE at most 0.0007 | holds |
| H4b: calibrated on chosen coats, it misses a target on random coats | 0.1728 at target 0.15 | excess [+0.0045, +0.0429], Holm p 0.023 | holds |

Every risk-aware ranking was compared with ranking by the mean on the same users. The figure shows
the change in NDCG@10 and in the share of disliked films in the top ten, with 95% intervals over
users, for each CVaR level, each penalty on the dislike probability, and ranking by the dislike
probability itself, the rule that minimises expected dislikes (Proposition 10). No setting lowers
the dislike share by an amount distinguishable from zero, and the lower CVaR levels cost the most
NDCG; at $`\alpha = 0.05`$ the cost passes the preregistered margin.

![Change in NDCG@10 and bad-hit rate@10 against mean ranking for every CVaR level and penalty](docs/figures/risk_return.svg)

Rating distributions on the test folds, mean over folds. The last two columns score the
predicted probability of a dislike, $`\Pr(r \le 2)`$.

| model | log loss | RMSE | Brier | ECE |
|---|---|---|---|---|
| Frank-Hall SVM | **1.250** | 0.933 | 0.1137 | 0.012 |
| SVOR | 1.278 | 0.931 | 0.1147 | **0.008** |
| MF + Gaussian noise | 1.279 | **0.917** | **0.1123** | 0.016 |
| ordinal logit | 1.301 | 0.954 | 0.1186 | 0.009 |

Conformal risk control when ratings are missing at random or self-selected, in the synthetic
benchmark fitted to MovieLens ([`results/crc_synthetic.md`](results/crc_synthetic.md)):

| missingness | target | risk on held-out rated items | realised risk on the catalogue |
|---|---|---|---|
| at random | 0.05 | 0.045 | 0.046 |
| self-selected | 0.05 | 0.046 | 0.131 |

Every risk here counts disliked recommended items per candidate item, the quantity conformal risk
control bounds. On Jester the conformal rule is within $`0.0004`$ of every target, and the plug-in
rule within $`0.0013`$, because the SVM is well calibrated there; a fixed threshold exceeds every
target. The share of disliked jokes among those kept is a different quantity that the guarantee does
not control: it lies above the target and below the base rate. In the synthetic benchmark, the risk
measured on held-out rated items does not exceed the target in either case, but the realised risk on
the catalogue follows it only when ratings are missing at random.

![Dislikes per candidate and dislike share of kept jokes on Jester, and catalogue risk in the synthetic benchmark](docs/figures/guarantee.svg)

## Theoretical results

[docs/theory.md](docs/theory.md) states and proves the theoretical foundations of the experimental
methodology, and the test suites of the study ([`tests/test_theory.py`](tests/test_theory.py)) and
of the library check its main statements numerically. For a rating $`X`$ on levels
$`v_1 \lt \dots \lt v_K`$, the lower-tail risk measure is

```math
\mathrm{CVaR}_\alpha(X) = \frac{1}{\alpha} \int_0^\alpha F^{-1}(t) \, dt ,
```

the mean of the worst $`\alpha`$-fraction of the distribution. Theorem 1 gives three closed forms on
a discrete scale, so it is evaluated without sampling or numerical integration. Theorem 2 shows that
it is $`1/\alpha`$-Lipschitz in the Wasserstein-1 distance, with a tight example,

```math
\bigl\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \bigr\rvert \le \frac{W_1(P, Q)}{\alpha},
```

so the gap between two items that guarantees their $`\mathrm{CVaR}_\alpha`$ order is $`1/\alpha`$
times the gap that guarantees their mean order, for the same distribution error (a sufficient
condition). Proposition 6 shows that sorting crossing threshold probabilities never increases a
convex error summed over the thresholds, so the Frank-Hall SVM's probabilities can be rearranged
into a valid distribution without increasing that error. Proposition 8 concerns common-shape
location families: when every predicted distribution is a shift of one shape with shared thresholds
and scale, $`F_i(v_j) = \Psi((\theta_j - m_i)/s)`$, rankings by the mean, by every
$`\mathrm{CVaR}_\alpha`$ and by every dislike probability preserve the stochastic order of the
family, with possible ties at degenerate thresholds, so risk-aware ranking with ties broken by the
mean coincides with expectation-based ranking. The condition is on the family of distributions: a
model with a single score whose distributions change shape with that score does not satisfy it.
Proposition 9 shows that the conformal guarantee on observed ratings transfers to the catalogue when
the held-out items are a uniform sample of it; that when disliked items are held out less often than
the average item, the guarantee gives no upper bound on the catalogue risk, which is then at least
about the target unless the risk evaluated at threshold zero already meets it; and that when users
choose by covariates, the difference can have either sign. Proposition 10 shows that ranking by the
dislike probability gives the fewest expected dislikes in a top-$`k`$ list, which makes it the
benchmark for any risk-aware ranking.

## The tailsvm library

The models and methods of this study are also distributed as a library,
[tailsvm](tailsvm/README.md), which is independent of the study's datasets: the threshold and
ordinal SVMs with calibrated distributions, a CVaR-SVM that minimises the conditional value at risk
of its hinge losses, the tail-risk rankers, and conformal risk control with an exact threshold and
the lower bound of
[Proposition 9(d)](docs/theory.md#6-conditions-for-catalogue-level-risk-identification). It is
written in Python, with the numerical core also in Rust and Julia, all three checked against the
same [test vectors](tailsvm/testdata/vectors.json), whose expected values are computed in exact
rational arithmetic, and tested on synthetic data only.

Since version 0.2.1 the library decides the following in exact rational arithmetic wherever a
rounding error could change the outcome: the order and the ties of a CVaR ranking in Python and Rust
(the corollary to Theorem 19), the cells of a ranking with a tolerance, the inequality that defines
the conformal threshold (Proposition 20), and the optimality certificate of the CVaR-SVM
(Proposition 21). Rankings by the mean, by the dislike probability or by the penalised mean compare
floating-point scores, and model fitting, calibration and prediction are floating-point computations
outside these guarantees. The computed CVaR comes with a proved bound on its rounding error (Theorem
19), evaluated exactly and rounded up, and a correctly rounded CVaR is available where the closed
form cancels. The CVaR ranker evaluates in rational arithmetic only the rows that the bound cannot
separate: its measured computational cost is comparable to conventional floating-point ranking on
the evaluated random workloads, and higher on rows constructed to be tied or nearly tied. The
certificate bounds the suboptimality of any finite weights and their distance to the optimal
weights, independently of the solver's reported convergence status. Each guarantee is linked to its
assumptions, its code and its tests in [TRACEABILITY.md](tailsvm/TRACEABILITY.md); the shared
contract of the three implementations is [SPEC.md](tailsvm/SPEC.md), the tests and the mutation
results are described in [TESTING.md](tailsvm/TESTING.md), and the measured costs in
[BENCHMARKS.md](tailsvm/BENCHMARKS.md).

The Python package is distributed through [PyPI](https://pypi.org/project/tailsvm/), the Rust crate
through [crates.io](https://crates.io/crates/tailsvm), and the Julia package, the reference
implementation that also runs in exact rational arithmetic, stays in
[`tailsvm/julia/`](tailsvm/julia/); it computes in `Float16`, `Float32`, `Float64`, `BigFloat` with
at least the 11 bits of precision of `Float16`, and `Rational{BigInt}`, and converts integers to one
of these types. The files of each version, with their checksums, bills of materials and the same
wheel as on PyPI, are on the
[releases page](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/releases). To
install the Python package, with the CVaR-SVM solver in the second line, the Rust crate, or the
Julia package from this repository,

```
pip install tailsvm==0.2.3
pip install "tailsvm[cvar]==0.2.3"
cargo add tailsvm@0.2.3
```

```julia
using Pkg; Pkg.add(url="https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System", subdir="tailsvm/julia", rev="tailsvm-v0.2.3")
```

The study code in `src/rasvm` predates the library and makes its CVaR ties at 12 decimals and its
conformal test in floating point. [`experiments/numerics_audit.py`](experiments/numerics_audit.py)
reruns the study with the exact decisions of tailsvm 0.2.1 in their place: every table of the
MovieLens, Coat, synthetic and development steps comes out byte for byte the same, and the conformal
threshold moves in 13 Jester calibrations as [REPORT.md](docs/REPORT.md) describes in Section 5. The
scope of the reviews of the study and the library, and the questions that remain open, are
documented in [docs/AUDIT.md](docs/AUDIT.md).

## Repository

```
src/rasvm/
  data/          pinned-digest download and loaders for MovieLens 100k, Jester and Coat
  features.py    training-only shrunk statistics
  models/        baselines, ordinal logit, Gaussian MF, Frank-Hall SVM, SVOR, Jester SVM
  risk.py        exact mean, P(r <= t), CVaR, Wasserstein-1
  rankers.py     mean, CVaR and dislike-penalty rankers
  metrics.py     tie-aware NDCG, recall, bad-hit rate; Brier, ECE
  evaluate.py    protocols P1 (rated items) and P2 (full catalogue)
  synthetic.py   rating world with known distributions and chosen missingness
  conformal.py   conformal risk control for recommendation sets
experiments/     one script per result file in results/
results/         every reported number, with the script that made it; per_user/ holds
                 per-user metrics with users replaced by row numbers
docs/            ROADMAP.md, theory.md, REPORT.md, AUDIT.md, PREREGISTRATION_COAT.md, figures/
paper/           the manuscript (main.pdf) and its figures
tailsvm/         the library: python/, rust/, julia/, their shared test vectors, SPEC.md,
                 TRACEABILITY.md, TESTING.md, BENCHMARKS.md and the mutation results
legacy/          the first notebook, unchanged, with ERRATA.md and reproduction scripts
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]" -c requirements/constraints.txt
pytest                                       # 188 tests; data tests skip without data

python -m rasvm.data fetch --root data       # or: install --from DIR (see Data)
cd experiments
python baselines.py --root ../data --out ../results            # step 4
python development.py --root ../data --out ../results          # validation only
python synthetic_study.py --root ../data --out ../results
python crc_synthetic.py --root ../data --out ../results
python selection_condition.py --root ../data --out ../results
python jester_crc.py --root ../data --stage dev --out ../results
python main.py --root ../data --out ../results                 # preregistered, test folds
python jester_crc.py --root ../data --stage test --out ../results
python coat_crc.py --root ../data --out ../results               # preregistered separately
python legacy_rerun.py --root ../data --out ../results
python numerics_audit.py --exact main --root ../data --out /tmp/audit  # after cp -r ../results /tmp/audit
python figures.py --results ../results --out ../docs/figures  # reads committed files only
python figures.py --format pdf --out ../paper/figures
```

On four CPU cores each script takes between a few minutes and about forty minutes; the fixed
legacy model is the slowest. Seeds are fixed in every script. The manuscript is published as a PDF,
and its LaTeX sources are not part of the repository.

## Data

The datasets are not in this repository and are never redistributed. The study uses
[MovieLens 100K](https://grouplens.org/datasets/movielens/100k) from GroupLens, whose
[terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) allow research use with a
citation of [Harper and Konstan (2015)](https://doi.org/10.1145/2827872) and forbid redistribution and commercial use
without permission, and [Jester dataset 1](https://eigentaste.berkeley.edu/dataset) from UC Berkeley,
free for research use with a citation of [Goldberg et al. (2001)](https://doi.org/10.1023/A:1011419012209), and
[Coat](https://www.cs.cornell.edu/~schnabts/mnar/) from Cornell, under CC BY-NC 4.0 with a citation
of [Schnabel et al. (2016)](https://proceedings.mlr.press/v48/schnabel16.html). Every file the
code reads is pinned by SHA-256 in [`src/rasvm/data/registry.py`](src/rasvm/data/registry.py), and loading refuses a file that
differs. The full reference lists, with links, are in [docs/theory.md](docs/theory.md#references)
and [docs/REPORT.md](docs/REPORT.md#references).

```bash
python -m rasvm.data fetch --root data     # download from GroupLens, UC Berkeley and Cornell
python -m rasvm.data install --from DIR    # or install from a local copy
python -m rasvm.data verify --root data
```

If `fetch` fails (on 2026-12-21 the GroupLens server failed certificate verification on Ubuntu
and the Jester server could not be reached from GitHub), download the archives in a browser and
run `python -m rasvm.data fetch --archives DIR`, or unzip them and use `install --from DIR`. The
digests are checked either way.

## History

The project began as a single notebook, kept unchanged in [`legacy/`](legacy/) with notes and reproduction
scripts ([`legacy/ERRATA.md`](legacy/ERRATA.md), [`results/legacy_rerun.md`](results/legacy_rerun.md)).

## Citation

To cite the tailsvm library, [CITATION.cff](CITATION.cff) gives the reference that GitHub shows
under "Cite this repository". To cite the study,

```bibtex
@misc{qacif2026riskaware,
  author = {Saad Qacif},
  title  = {Risk-Aware {SVM} Recommendation: a preregistered test of tail-risk ranking},
  year   = {2026},
  url    = {https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System}
}
```

## Licence

The code is licensed under the [Apache License 2.0](LICENSE), copyright 2026 Saad Qacif. Anyone
may use, change, publish and sell it. Whoever passes it on, changed or not, must include a copy of
the licence, keep the copyright and attribution notices of the source files, keep the credit in
[NOTICE](NOTICE) readable in what they distribute, and state prominently in each file they changed
that they changed it. They may add their own copyright for their changes beside these notices, not
in their place. Section 4 of the licence sets these conditions, and Section 6 gives no right to
use the name tailsvm beyond saying where the work comes from.

tailsvm 0.2.1 and earlier, and this repository up to commit 5ac5440, were released under the MIT
licence and stay available under it. The datasets are not included and keep their own terms.

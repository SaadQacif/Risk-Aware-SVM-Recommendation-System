# Risk-Aware SVM Recommendation

[![ci](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/actions/workflows/ci.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.x-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-Ruff-D7FF64?logo=ruff&logoColor=D7FF64)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Does ranking by the lower tail of a predicted rating distribution keep disliked items out of a
recommendation list? This repository answers that question for ordinal SVMs on MovieLens 100k
and Jester, with a preregistered analysis, proofs of the results it relies on, and a synthetic
world where the true answer is known.

![Two films with the same mean rating: as alpha falls from 1 to 0.2, their lower-tail CVaRs separate](docs/figures/cvar_sweep.gif)

The idea in one picture. The two films have the same mean rating, 3.0. The dark bars are the worst
$`\alpha`$-fraction of each film's rating distribution, and $`\mathrm{CVaR}_\alpha`$ is their
average. As $`\alpha`$ falls from 1 to 0.2, the steady film's CVaR falls only to 2.4 while the
polarising film's drops to 1.0, so a ranking by CVaR tells them apart where the mean cannot.

**Short answer.** A threshold (Frank-Hall) SVM gives the best log loss of the four
distributional models tested, though not the lowest calibration error for a dislike. Ranking by
its $`\mathrm{CVaR}_\alpha`$ does not lower the share of disliked items in a top-10 list: the
change is $`+0.0005`$ (95% CI $`[-0.0010, +0.0020]`$) at a cost of $`0.0035`$ in NDCG@10. Two facts
explain it. Any model with one score per pair ranks by CVaR exactly as it ranks by the mean, so
most models cannot test the idea at all; and for the one that can, tail estimation error is
several times larger than the gain that exists even in a synthetic world built to contain it.
Conformal risk control, by contrast, keeps the dislike rate of a recommendation set at its target
on Jester ($`0.0496`$ for a target of $`0.05`$), and the synthetic world shows by how much that
guarantee fails when users choose what to rate.

The full write-up is in [docs/REPORT.md](docs/REPORT.md), the proofs in
[docs/theory.md](docs/theory.md) and the preregistration in [PREREGISTRATION.md](PREREGISTRATION.md).

## How it works

A threshold SVM is trained for each event $`r > k`$, its scores are turned into probabilities by
Platt scaling fitted on held-out folds, and the four probabilities are sorted so that they form a
valid distribution over the five rating levels. That distribution is used twice: to rank items by
a risk measure instead of the mean, and to choose recommendation sets whose dislike rate is
controlled by conformal risk control.

```mermaid
flowchart TB
  A["ratings (user, item, 1 to 5)"] --> B["threshold SVMs, one per event r > k"]
  B --> C["cross-fitted Platt scaling and rearrangement"]
  C --> D["predicted distribution of the rating"]
  D --> E["rank by CVaR or by the mean"]
  D --> F["conformal sets with a target dislike rate"]
```

Whether a learned model can find differences like the one in the animation in real ratings, and
whether ranking on them keeps disliked films out of a top-10 list, is the question the study
tests.

## Results

The preregistered tests pool the five official MovieLens test folds with one unit per user and
are Holm-corrected (`results/main.md`); H3 uses the Jester test users (`results/jester_test.md`).

| hypothesis | result | estimate (95% CI) | verdict |
|---|---|---|---|
| H1: the SVM's dislike probability is no worse than the ordinal logit's (Brier, margin 0.002) | SVM better | -0.0049 [-0.0057, -0.0041] | holds |
| H1: no worse than MF with Gaussian noise | SVM worse | +0.0014 [+0.0004, +0.0024] | fails |
| H2: CVaR ranking lowers bad-hit@10 | no change | +0.0005 [-0.0010, +0.0020] | fails |
| H2: at an NDCG@10 cost under 0.01 | cost 0.0035 | -0.0035 [-0.0052, -0.0017] | holds |
| H3: conformal risk control meets targets 0.05, 0.10, 0.15 on Jester | 0.0496, 0.0996, 0.1497 | Monte Carlo SE at most 0.0001 | holds |

Every risk-aware ranking was compared with ranking by the mean on the same users. The figure shows
the change in NDCG@10 and in the share of disliked films in the top ten, with 95% intervals over
users, for each CVaR level and each penalty on the dislike probability. No setting lowers the
dislike share by an amount distinguishable from zero, and the lower CVaR levels cost the most
NDCG; at $`\alpha = 0.05`$ the cost passes the preregistered margin.

![Change in NDCG@10 and bad-hit rate@10 against mean ranking for every CVaR level and penalty](docs/figures/risk_return.svg)

Rating distributions on the test folds, mean over folds. The last two columns score the
predicted probability of a dislike, $`\Pr(r \le 2)`$.

| model | log loss | RMSE | Brier | ECE |
|---|---|---|---|---|
| Frank-Hall SVM | **1.250** | 0.933 | 0.1137 | 0.013 |
| SVOR | 1.278 | 0.932 | 0.1148 | 0.010 |
| MF + Gaussian noise | 1.279 | **0.917** | **0.1123** | 0.016 |
| ordinal logit | 1.301 | 0.954 | 0.1186 | **0.009** |

Conformal risk control when ratings are missing at random or self-selected, in the synthetic
world fitted to MovieLens (`results/crc_synthetic.md`):

| missingness | target | risk on rated items | true risk on the unseen catalogue |
|---|---|---|---|
| at random | 0.05 | 0.045 | 0.046 |
| self-selected | 0.05 | 0.046 | 0.127 |

On Jester the conformal rule lands on the diagonal at every target, and so does the plug-in rule,
because the SVM is well calibrated there; a fixed threshold misses at every target. In the
synthetic world, the risk measured on rated items stays at the target in both cases, but the true
risk on the unseen catalogue follows it only when ratings are missing at random.

![Realised dislike rate against target on Jester, and observed and true risk in the synthetic world](docs/figures/guarantee.svg)

## What the theory says

[docs/theory.md](docs/theory.md) states and proves what the experiments lean on, and
`tests/test_theory.py` checks each statement numerically. For a rating $`X`$ on levels
$`v_1 \lt \dots \lt v_K`$, the lower-tail risk measure is

```math
\mathrm{CVaR}_\alpha(X) = \frac{1}{\alpha} \int_0^\alpha F^{-1}(t) \, dt ,
```

the mean of the worst $`\alpha`$-fraction of the distribution. Theorem 1 gives three
closed forms on a discrete scale, so it is computed exactly, ties included. Theorem 2 shows
that it is $`1/\alpha`$-Lipschitz in the Wasserstein-1 distance, with a tight example,

```math
\bigl\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \bigr\rvert \le \frac{W_1(P, Q)}{\alpha},
```

so ranking by $`\mathrm{CVaR}_\alpha`$ needs distribution estimates $`1/\alpha`$ times more accurate
than ranking by the mean. Proposition 6 shows that sorting crossing threshold probabilities never
increases any convex loss, which makes the Frank-Hall SVM's distribution valid at no cost.
Proposition 8 shows that when every predicted distribution is a shift of one shape,
$`F_i(v_j) = \Psi((\theta_j - m_i)/s)`$, the mean, every $`\mathrm{CVaR}_\alpha`$ and every
$`\Pr(X \le t)`$ give the same ranking, so single-index models cannot rank by risk. Proposition 9
shows that the conformal guarantee on observed ratings transfers to the unseen catalogue when the
held-out items are a uniform sample of it, and not otherwise.

## Repository

```
src/rasvm/
  data/          pinned-digest download and loaders for MovieLens 100k and Jester
  features.py    training-only shrunk statistics
  models/        baselines, ordinal logit, Gaussian MF, Frank-Hall SVM, SVOR, Jester SVM
  risk.py        exact mean, P(r <= t), CVaR, Wasserstein-1
  rankers.py     mean, CVaR and dislike-penalty rankers
  metrics.py     tie-aware NDCG, recall, bad-hit rate; Brier, ECE
  evaluate.py    protocols P1 (rated items) and P2 (full catalogue)
  synthetic.py   rating world with known distributions and chosen missingness
  conformal.py   conformal risk control for recommendation sets
experiments/     one script per result file in results/
results/         every reported number, with the script that made it
docs/            ROADMAP.md, theory.md, REPORT.md, figures/
legacy/          the first notebook, unchanged, with ERRATA.md and reproduction scripts
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]" -c requirements/constraints.txt
pytest                                       # 171 tests; data tests skip without data

python -m rasvm.data fetch --root data       # or: install --from DIR (see Data)
cd experiments
python baselines.py --root ../data --out ../results            # step 4
python development.py --root ../data --out ../results          # validation only
python synthetic_study.py --root ../data --out ../results
python crc_synthetic.py --root ../data --out ../results
python jester_crc.py --root ../data --stage dev --out ../results
python main.py --root ../data --out ../results                 # preregistered, test folds
python jester_crc.py --root ../data --stage test --out ../results
python legacy_rerun.py --root ../data --out ../results
python figures.py --results ../results --out ../docs/figures  # needs main.py's raw tables
```

On four CPU cores each script takes between a few minutes and about forty minutes; the fixed
legacy model is the slowest. Seeds are fixed in every script.

## Data

The datasets are not in this repository. Every file the code reads is pinned by SHA-256 in
`src/rasvm/data/registry.py`, and loading refuses a file that differs.

```bash
python -m rasvm.data fetch --root data     # download from GroupLens and UC Berkeley
python -m rasvm.data install --from DIR    # or install from a local copy
python -m rasvm.data verify --root data
```

If `fetch` fails (on 2026-12-21 the GroupLens server failed certificate verification on Ubuntu
and the Jester server could not be reached from GitHub), download the archives in a browser and
run `python -m rasvm.data fetch --archives DIR`, or unzip them and use `install --from DIR`. The
digests are checked either way.

## History

The first version of this project was a single notebook. Its results do not hold: its scoring
code returned one constant probability, and its Jester labels could be computed from two of its
features. It is kept unchanged in `legacy/` with an errata and scripts that reproduce each
problem. With those bugs fixed (`results/legacy_rerun.md`), its model gives each user their own
list again, and recalls fewer liked films than ranking by popularity (recall@10 0.080 against
0.136).

## Citation

```bibtex
@misc{qacif2026riskaware,
  author = {Saad Qacif},
  title  = {Risk-Aware {SVM} Recommendation: a preregistered test of tail-risk ranking},
  year   = {2026},
  url    = {https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System}
}
```

## Licence

Code: MIT. The datasets are not included and keep their own terms.

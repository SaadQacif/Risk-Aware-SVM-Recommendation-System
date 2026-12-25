# Risk-Aware SVM Recommendation System

Work in progress. The question this project studies:

> When an ordinal SVM is turned into a predictive distribution over a user's rating, are its
> lower-tail estimates calibrated well enough that ranking by CVaR, rather than by the mean,
> lowers the share of disliked items in a top-10 list at a small, measured cost in ranking
> accuracy?

Data: MovieLens 100k (official folds u1-u5) and Jester dataset 1. Plan, hypotheses and steps:
[docs/ROADMAP.md](docs/ROADMAP.md).

The first version of this project was a single notebook. Its results do not hold; it is kept
unchanged in `legacy/` with an errata and scripts that reproduce each problem.

## Results

Nothing here should be read as a result until it appears in `results/` with the code that
produced it. So far that is the baseline table, `results/baselines.md`, made by
`python experiments/baselines.py --root data`. The hypotheses are not tested yet.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c requirements/constraints.txt
pytest
```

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

## Licence

Code: MIT. The datasets are not included and keep their own terms.

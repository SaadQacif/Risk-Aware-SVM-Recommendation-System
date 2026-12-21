# Risk-Aware SVM Recommendation System

Work in progress. The question this project studies:

> When an ordinal SVM is turned into a predictive distribution over a user's rating, are its
> lower-tail estimates calibrated well enough that ranking by CVaR, rather than by the mean,
> lowers the share of disliked items in a top-10 list at a small, measured cost in ranking
> accuracy?

Data: MovieLens 100k (official folds u1-u5) and Jester dataset 1.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c requirements/constraints.txt
pytest
```

## Licence

Code: MIT. The datasets are not included and keep their own terms.

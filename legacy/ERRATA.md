# Errata for [`svm_recommendation_system.ipynb`](svm_recommendation_system.ipynb)

The notebook in this folder is the first version of the project, kept byte for byte as it was.
Its results do not hold. This file lists what is wrong so that nothing from it is reused by
mistake. Items marked *(reproduced)* are re-run by the scripts in [`checks/`](checks/) on the pinned data:

```bash
python legacy/checks/movielens_serving_bug.py --root data
python legacy/checks/jester_leakage.py --root data
```

Exact outputs are in [`checks/expected-output.txt`](checks/expected-output.txt).

## A. Bugs that invalidate the results

**A1. The SVM returns one constant probability when recommending.** *(reproduced)*
Training features divide the last timestamp by 1e9 (cell 17); the scoring helper
`_get_features` (cell 22), used by every recommender, divides by 1e6. After the scaler fitted on
training rows (mean 0.8857, sd 0.0055), that feature sits about 160,000 standard deviations from
the training data, every RBF kernel term underflows to 0, and the output collapses to the
intercept: one value for every user and every item. Re-run: with 1e9, user 15's scores range
from 0.02 to 0.99 over 1,682 items; with 1e6, all users and items get 0.2813. In the saved
notebook the constant is 0.2607 in cells 22-39 and 0.3209 in the summary table of cell 42, which
comes from a different kernel session. So sections 6-14 rank only by item mean rating and
popularity, which is why the hybrid method returns the same five films, `[408, 318, 169, 483,
64]`, for users 15, 20, 25 and 30.

**A2. Jester: the label can be computed from two features.** *(reproduced)*
`rating_deviation = rating - joke_mean` and `joke_mean` are both features and the label is
`rating > 0`, so `rating_deviation + joke_mean > 0` is the label. That rule, with no model,
scores 1.0000 accuracy. User features are also computed from all of a user's ratings, including
the target one. AUC 1.000, Brier 0.002, the fuzzy-vs-direct comparison, the bias-variance figures
and VaR/CVaR in sections 17.2-17.6 follow from this leak.

**A3. No held-out evaluation of recommendations.**
"Satisfaction" is the mean of item averages computed on all 100,000 ratings, and the fractional
and hybrid methods choose items by that same quantity; "engagement" is the constant from A1.
Nothing checks whether a user rates the recommended items well. The official u1-u5 folds are
not used, and the 20-user comparisons have no confidence intervals or tests.

## B. Leakage and protocol

**B1.** User and item features are computed on the full dataset, including test pairs.

**B2.** The scaler is fit before the train/test split (cell 19).

**B3.** Row-level random splits; on Jester 88.9% of test rows belong to a user also in train *(reproduced)*, with features built from all rows.

**B4.** Negatives are uniform random unseen pairs, so the task mostly detects popularity: item popularity alone gives AUC 0.834 against 0.902 for the SVM *(reproduced)*. Unseen is not disliked.

**B5.** Unseeded sampling (cells 17, 24, 32). The saved outputs come from at least two kernel sessions (execution counts run 4-23 in the MovieLens part, restart at 7 in the Jester part, and cell 42 has none), so the notebook as saved cannot be re-run to the same numbers. The Jester path is hard-coded to a Windows desktop folder.

## C. Mathematical and modelling errors

**C1.** Cell 1 writes $`\Pr(y = 1 \mid x) = 1/(1 + e^{-f(x)})`$. scikit-learn fits [Platt's](https://ei.is.mpg.de/publications/974)
$`1/(1 + e^{A f(x) + B})`$ with internal 5-fold cross-validation; cell 44 states it correctly.

**C2.** The "bilevel" upper level optimises nothing: its objective is defined and never called; the platform draws 100 random candidates. Cell 7 then calls the outcome a Nash equilibrium, which is not the Stackelberg concept the section describes.

**C3.** The "fractional" objective `sum(Q)/k` with fixed k is an average, not a fractional programme. Its recency term is `t.max()/t.max() = 1` for every item.

**C4.** The primary genre is the first flag in column order; 849 of 1,682 films have several flags *(reproduced)*, so diversity depends on column order.

**C5.** The robust-SVM constraint in cell 44 has the wrong sign: a chance constraint under Gaussian noise gives

```math
y \, (w^{\top} x + b) - \kappa \sqrt{w^{\top} \Sigma w} \ge 1 - \xi .
```

**C6.** VaR/CVaR are computed on $`\lvert p - y \rvert`$ of a classifier, not on the loss of a recommendation. The CVaR code `mean(err[err >= VaR])` is wrong at ties: toy losses with $`\mathrm{VaR}_{0.9} = 0`$ give 0.0147 instead of the correct 0.1471 *(reproduced)*.

**C7.** Two different ECE definitions are used (unweighted in cell 51, weighted in cell 59).

**C8.** The "bias" estimate includes label noise; the quoted PAC bound uses VC dimension, which is infinite for an RBF kernel.

**C9.** The fuzzy rules take a "noise" input computed from test-set predictions (cell 53), and the significance tests are per-sample tests on one split, which ignore training variance ([Dietterich 1998](https://doi.org/10.1162/089976698300017197); [Nadeau and Bengio 2003](https://doi.org/10.1023/A:1024068626366)).

## Claims withdrawn

Outperforming popularity on all metrics; continuous improvement from the adaptive controller;
improved diversity (the notebook's own entropy is 3.9% lower than popularity); ECE below 0.01;
a 62% error reduction from fuzzy tuning; generalisation beyond Jester.

# tailsvm

Risk-aware support vector machines for ordered outcomes: ordinal SVMs that return calibrated
predictive distributions, a linear SVM that minimises the conditional value at risk of its hinge
losses with an exact optimality certificate, rankers built on lower-tail risk, and conformal risk
control with an exactly decided threshold. The estimators follow the scikit-learn API.

The package is attached as a wheel to each
[GitHub release](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/releases) and
needs Python 3.11 or later; the extra `cvar` adds CVXPY for `CVaRSVM`.

```bash
pip install "tailsvm[cvar] @ https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/releases/download/tailsvm-v0.2.1/tailsvm-0.2.1-py3-none-any.whl"
```

```python
import numpy as np
from tailsvm import ConformalRiskControl, ThresholdSVM, lower_cvar, rank

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5))
y = np.digitize(X @ [1.0, -0.5, 0.3, 0.0, 0.2] + rng.logistic(size=600), [-1.5, -0.5, 0.5, 1.5]) + 1

model = ThresholdSVM(C=1.0).fit(X[:400], y[:400])  # labels 1 to 5
P = model.predict_proba(X[400:])  # one distribution per row
cvar = model.predict_cvar(X[400:], alpha=0.2)  # mean of the worst 20% of outcomes
top = rank(model.classes_, P, k=10, by="cvar", alpha=0.2)

levels = np.arange(1.0, 6.0)
print(lower_cvar(levels, [[0.1, 0.1, 0.2, 0.3, 0.3]], 0.2))  # [1.5]: (0.1 * 1 + 0.1 * 2) / 0.2

# keep, per user, the candidates whose dislike probability is low enough that on a new user
# (exchangeable with these) the expected number of disliked kept candidates, divided by the
# number of all that user's candidates, is at most 0.1; it is not the share among kept ones
p_bad = P[:, :2].sum(axis=1).reshape(20, 10)  # P(rating <= 2) of 10 candidates per user
y_bad = (y[400:] <= 2).astype(float).reshape(20, 10)
crc = ConformalRiskControl(epsilon=0.1).fit(p_bad, y_bad)
kept = crc.keep(p_bad)
```

The mathematics, with proofs and the distinction between guarantees in exact and in floating
point arithmetic, is in [docs/theory.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/docs/theory.md).
The API reference of this version is [API.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/python/API.md),
the contract shared with the Rust and Julia implementations is
[SPEC.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/SPEC.md),
and the changes and how to upgrade from 0.1 are in
[CHANGELOG.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/CHANGELOG.md) and
[MIGRATION.md](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/blob/main/tailsvm/MIGRATION.md).
The package ships no data and downloads nothing. It is MIT licensed.

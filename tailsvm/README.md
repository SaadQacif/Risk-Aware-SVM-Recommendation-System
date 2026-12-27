# tailsvm

Risk-aware support vector machines in Python, with the numerical core in Rust and Julia. The
library collects the models and methods of the study in this repository in a form that applies to
any data: ordinal SVMs that return calibrated predictive distributions over ordered labels, a
linear SVM that minimises the conditional value at risk of its hinge losses, rankers built on the
lower tail of a distribution, and conformal risk control for recommendation sets with an exact
threshold and a lower bound. It ships no data and downloads nothing.

## What is in it

A predictive distribution is a probability vector $`p`$ over levels $`v_1 \lt \dots \lt v_K`$,
with $`F_j = p_1 + \dots + p_j`$. The lower-tail conditional value at risk at level
$`\alpha \in (0, 1]`$ has three closed forms,

```math
\mathrm{CVaR}_\alpha = \frac{1}{\alpha} \sum_{j=1}^{K} v_j \min\bigl(p_j, (\alpha - F_{j-1})^{+}\bigr) = v_K - \frac{1}{\alpha} \int_{v_1}^{v_K} \min\bigl(F(x), \alpha\bigr) \, dx = \max_{c} \Bigl\lbrace c - \frac{1}{\alpha} \mathbb{E}\bigl[(c - X)^{+}\bigr] \Bigr\rbrace ,
```

and it is $`1/\alpha`$-Lipschitz in the Wasserstein-1 distance, with a constant that cannot be
improved. The proofs are in [docs/theory.md](../docs/theory.md); `tailsvm.risk` implements the
forms, an exact rational reference and $`W_1`$.

`ThresholdSVM` fits one linear SVM with the squared hinge loss for each event $`y \gt v_t`$
(Frank and Hall), maps each score to a probability with Platt's sigmoid fitted on cross-fitted
decision values, and sorts the
$`K - 1`$ estimates into a monotone sequence, which never increases a convex error summed over
thresholds. `OrdinalSVM` learns one score shared by all thresholds (after Chu and Keerthi) with a
cumulative-logit calibration. Both take an optional featurizer, refitted on the fitting part of
every calibration fold, so no calibration label reaches the features of the model it calibrates.

`CVaRSVM` solves, for labels $`y_i \in \lbrace -1, +1 \rbrace`$ and hinge losses
$`\ell_i = (1 - y_i (w^{\top} x_i + b))^{+}`$,

```math
\min_{w, b} \; \frac{1}{2} \lVert w \rVert^2 + C \, \mathrm{CVaR}^{\uparrow}_\alpha(\ell_1, \dots, \ell_n), \qquad \mathrm{CVaR}^{\uparrow}_\alpha(\ell) = \min_{c} \Bigl\lbrace c + \frac{1}{\alpha n} \sum_{i=1}^{n} (\ell_i - c)^{+} \Bigr\rbrace ,
```

where the upper-tail CVaR is the mean of the largest $`\alpha`$-fraction of the losses. At
$`\alpha = 1`$ it is the soft-margin SVM with penalty $`C/n`$. For $`\alpha \lt 1`$ it is a
$`\nu`$-SVM with $`\nu = \alpha`$ whose margin parameter is capped at 1, and the tests check the
three regimes that follow: the $`\nu`$-SVM solution when the cap does not bind, the soft-margin
SVM with penalty $`C / (\alpha n)`$ when it does, and $`w = 0`$ when $`\alpha`$ is small against
the share of points a linear rule gets wrong.

`tailsvm.rankers` scores items by the mean, by $`\mathrm{CVaR}_\alpha`$ in lexicographic order
with the mean (so a tie-break never reverses a strict CVaR order), by the dislike probability,
which minimises the expected number of dislikes in a top-$`k`$ list, and by a penalised mean. If
every distribution is a shift of one shape, all of these rank items as the mean does.

`ConformalRiskControl` keeps, for each user, the candidates with $`1 - p_{ij} \gt \lambda`$ and
controls the loss $`L_i(\lambda) = \frac{1}{m_i} \sum_j \mathbf{1}\lbrace 1 - p_{ij} \gt \lambda \rbrace \, y_{ij}`$,
disliked kept candidates per candidate, by

```math
\hat\lambda = \inf \Bigl\lbrace \lambda \in [0, 1] : \frac{n}{n+1} \cdot \frac{1}{n} \sum_{i=1}^{n} L_i(\lambda) + \frac{1}{n+1} \le \varepsilon \Bigr\rbrace ,
```

which gives $`\mathbb{E}[L_{n+1}(\hat\lambda)] \le \varepsilon`$ for exchangeable users. The mean
loss jumps only at the values $`1 - p_{ij}`$ of disliked candidates, so the infimum is computed
exactly. When every jump of the mean loss over the $`n + 1`$ users is at most $`1/(n+1)`$,
$`\mathbb{E}[L_{n+1}(\hat\lambda)] \ge \mathbb{E}[\min\lbrace \bar R(0), \varepsilon - 2/(n+1) \rbrace]`$,
with $`\bar R(0)`$ the mean loss of recommending every candidate (`risk_floor`). The guarantee
covers the observed loss only: `observed_minus_catalogue` gives the exact gap to the catalogue
risk when candidates are not a uniform sample of the catalogue.

`tailsvm.datasets` reads MovieLens 100K, Jester dataset 1 and Coat from copies the user has
downloaded, and gives each one's source, terms and citation.

## Use

```python
from tailsvm import ThresholdSVM, ConformalRiskControl, rank

model = ThresholdSVM(C=0.1).fit(X_train, y_train)  # y in {1, ..., 5}
P = model.predict_proba(X_candidates)  # one distribution per row
top = rank(model.levels_, P, k=10, by="cvar", alpha=0.2)  # indices of the top ten

crc = ConformalRiskControl(epsilon=0.1).fit(p_bad_cal, y_bad_cal)
kept = crc.keep(p_bad_new)  # boolean masks per user
```

## Install and test

```bash
pip install "tailsvm/python[dev]"          # Python 3.11 or later; [cvar] adds cvxpy for CVaRSVM
pytest tailsvm/python
cargo test --manifest-path tailsvm/rust/Cargo.toml
julia --project=tailsvm/julia -e 'using Pkg; Pkg.test()'
```

The three implementations are checked against the same vectors in `tailsvm/testdata`, made by
`tailsvm/scripts/make_vectors.py` from exact rational arithmetic and synthetic inputs. Every test
uses synthetic data.

## Data and licence

The code is MIT. The datasets that `tailsvm.datasets` reads keep their own terms: MovieLens 100K
is for research use and may not be redistributed without permission, Jester is free for research
use with a citation, and Coat is CC BY-NC 4.0.

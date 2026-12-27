# Preregistration addendum: conformal risk control on Coat

Frozen at the commit that adds this file. It was written before any Coat file was downloaded,
opened or read. The analysis is [`experiments/coat_crc.py`](../experiments/coat_crc.py), which refuses to run without this
file; any change to it after this commit is listed under Deviations below. The main
preregistration ([`PREREGISTRATION.md`](../PREREGISTRATION.md)) is unchanged.

## What is known before the data

No Coat file has been seen. The facts used here come from the paper that released the data
([Schnabel et al. 2016](https://proceedings.mlr.press/v48/schnabel16.html), Section 6.5): 290
users and 300 coats; each user rated 24 coats they had explored while shopping (self-selected)
and 16 coats picked uniformly at random, on a five-point scale; the release includes user
covariates and item covariates (gender, coat type, colour, whether the coat was promoted). The
data are released under CC BY-NC 4.0 and are not redistributed here.

Every other choice below was made from work whose results are known: the MovieLens and Jester
analyses ([`results/main.md`](../results/main.md), [`results/jester_test.md`](../results/jester_test.md)) and the synthetic world
([`results/crc_synthetic.md`](../results/crc_synthetic.md)), where conformal risk control calibrated on self-selected ratings
left a realised catalogue risk of 2.1 to 2.6 times the target at the middle self-selection
strength.

## The question

Proposition 9 of [`docs/theory.md`](theory.md) says that calibration on self-selected held-out ratings
controls the risk on the items users choose to rate, not on the catalogue. Coat makes the
catalogue side measurable on real users, because the random ratings are drawn by the
experimenters and not by the users.

For user $`i`$ write $`p_{ij}`$ for the model's $`\Pr(r_{ij} \le 2)`$ and
$`S_i(\lambda) = \{ j : 1 - p_{ij} > \lambda \}`$ for the recommended set at strictness
$`\lambda`$. Let $`H_i`$ be 8 held-out self-selected coats and $`U_i`$ the 16 random coats. The
two losses are

```math
L^{\mathrm{sel}}_i(\lambda) = \frac{1}{8} \sum_{j \in H_i} \mathbf{1}[j \in S_i(\lambda)] \, \mathbf{1}[r_{ij} \le 2],
\qquad
L^{\mathrm{rand}}_i(\lambda) = \frac{1}{16} \sum_{j \in U_i} \mathbf{1}[j \in S_i(\lambda)] \, \mathbf{1}[r_{ij} \le 2].
```

If $`U_i`$ is a uniform sample without replacement from a set $`C_i`$ of coats, fixed given the
ratings, then by linearity of expectation

```math
\mathbb{E}\big[ L^{\mathrm{rand}}_i(\lambda) \mid r_{i\cdot} \big] = T_i(\lambda) = \frac{1}{|C_i|} \sum_{j \in C_i} \mathbf{1}[j \in S_i(\lambda)] \, \mathbf{1}[r_{ij} \le 2],
```

the realised catalogue risk of Proposition 9 restricted to $`C_i`$. The paper does not say
whether $`C_i`$ is the whole catalogue or the coats user $`i`$ did not self-select; the report
states which the release supports and reads $`T_i`$ accordingly.

## Fixed procedure

A dislike is a rating $`r \le 2`$. For each user, in increasing user order, a permutation drawn
from `numpy.random.default_rng(0)` sets aside 8 of the 24 self-selected ratings as $`H_i`$; the
model is fitted on the other 16 per user. The model is the [Frank-Hall](https://doi.org/10.1007/3-540-44795-4_13) SVM of the main study,
unchanged, with Coat's one-hot item covariates in the place of the MovieLens genres; user
covariates are not used. Its $`C`$ is chosen from $`\{0.001, 0.003, 0.01, 0.03\}`$ by validation
log loss after withholding 4 of each user's 16 fitting ratings (seed 1), and the model is then
refitted on all 16. The script reads the random ratings only after $`C`$ is chosen and the final
model is fitted. Conformal risk control is `rasvm.conformal.risk_control` with $`B = 1`$ on the
grid of 1001 points, at $`\varepsilon \in \{0.05, 0.10, 0.15\}`$.

**H4a (the guarantee holds where exposure is random).** Over 500 random 50/50 splits of the 290
users (seed 4), calibrate $`\hat\lambda`$ on $`L^{\mathrm{rand}}`$ of the calibration users and
evaluate $`L^{\mathrm{rand}}`$ on the other users. H4a holds if, for all three $`\varepsilon`$,
the mean realised risk over splits is at most $`\varepsilon + 2\,\mathrm{SE}`$, with
$`\mathrm{SE}`$ the standard deviation over splits divided by $`\sqrt{500}`$. This is the rule of
H3 on Jester.

**H4b (the guarantee does not carry over from chosen to random exposure).** Calibrate
$`\hat\lambda_{\mathrm{sel}}`$ on $`L^{\mathrm{sel}}`$ of all 290 users and let

```math
\Delta(\varepsilon) = \frac{1}{290} \sum_{i} L^{\mathrm{rand}}_i(\hat\lambda_{\mathrm{sel}}) - \varepsilon .
```

The 95% interval is the percentile interval of 10,000 bootstrap resamples of users (seed 5),
with $`\hat\lambda_{\mathrm{sel}}`$ recomputed in each resample, and the one-sided p-value of
$`\Delta(\varepsilon) \le 0`$ is the share of resamples with $`\Delta \le 0`$. Conformal risk
control promises the bound at every level, so the guarantee fails to carry over if it fails at
one: H4b holds if, for at least one $`\varepsilon`$, the [Holm](https://www.jstor.org/stable/4615733)-adjusted p-value over the three
levels is below 0.05. The interval at every level is the result to read either way. The sign of
$`\Delta`$ is fixed when the chance that a user rates a coat depends on the rating and is no
higher than average for disliked coats ([`docs/theory.md`](theory.md), Proposition 9 continued): then
$`\Delta`$ is at least about 0. It is not fixed when the choice depends on the coats'
covariates: with exact probabilities and choice by a low dislike probability, the rule is
conservative at a small target and exceeds a large one ([`tests/test_coat.py`](../tests/test_coat.py),
`test_analysis_on_known_probabilities`). Coat's users chose coats while browsing by facets, so
both kinds of selection may act.

## Reported, not tested

The same 500 splits with calibration and evaluation on $`L^{\mathrm{sel}}`$, where the guarantee
applies; the split version of H4b; the plug-in rule of [`experiments/jester_crc.py`](../experiments/jester_crc.py); dislike base
rates, Brier score, expected calibration error and log loss of $`p_{ij}`$ on the held-out
self-selected and on the random ratings; mean set sizes, the dislike share among recommended
coats and the share of users with an empty set; and the ratio of the realised random-exposure
risk to $`\varepsilon`$. For ranking, each user's 16 random coats are ranked by the mean, by
$`\mathrm{CVaR}_\alpha`$ at each level of `rasvm.rankers.ALPHAS` and by the dislike probability,
with bad-hit@5 and NDCG@5 and bootstrap intervals over users for the change against the mean.
With 290 users and 16 coats each these are descriptive.

## What stops the analysis

If the release does not have 290 users, 300 coats, 24 self-selected and 16 random ratings per
user on a five-point scale, the script stops, and the difference and how it is handled are
written under Deviations before any rating is analysed.

## Deviations

Dec 27, 2026, before any Coat file was downloaded or read. The first version of this file
stated that $`\Delta`$ is positive and required the interval to lie above 0 at all three levels.
Writing the test of the analysis on synthetic users with known dislike probabilities showed that
the sign is not fixed when the choice depends on the coats' covariates: there the rule was
conservative at $`\varepsilon = 0.05`$ and exceeded $`\varepsilon = 0.15`$. The rule for H4b was therefore changed to the one above, which matches
what the guarantee promises (control at every level). Nothing else changed.

Dec 27, 2026, after the release was installed and its structure checked, before any rating was
analysed. The release matches the paper: 290 users, 300 coats, 24 self-selected and 16 random
ratings per user, ratings 1 to 5, and 33 one-hot item columns for the four covariates. Some
random coats are also among a user's self-selected coats, so the random coats were drawn from
the whole catalogue and $`C_i`$ is all 300 coats. Some random coats are therefore among the coats
the model was fitted on; the H4b statistic computed without them is added as a descriptive
check, together with the number of such pairs and whether a coat rated in both files has the
same rating in both.

Dec 27, 2026, after the analysis. The sentence above that "$`\Delta`$ is at least about 0" when
disliked coats are no more likely than average to be chosen rested on a lower bound in
[`docs/theory.md`](theory.md) that needs a boundary term (now Proposition 9(d), with the condition above now Proposition 9(b)): it holds only when
recommending every coat has an observed loss above the target. H4a and H4b and their rules are
unchanged. Any later change is listed here with its reason and date.

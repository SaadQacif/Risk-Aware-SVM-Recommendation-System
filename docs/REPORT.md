# Report

This is the write-up of the preregistered study in `PREREGISTRATION.md`. Every number below is
read from a file in `results/`, made by the script named next to it. Proofs are in
`docs/theory.md`.

## 1. Question and short answer

Can an ordinal SVM, turned into a predictive distribution over a user's rating, rank items by a
lower-tail risk measure, $`\mathrm{CVaR}_\alpha`$, so that fewer disliked items reach a top-10 list, at a small cost
in ranking accuracy? And can conformal risk control turn the dislike rate of a recommendation
set into a finite-sample guarantee?

![Two rating distributions with mean 3.0 and lower-tail CVaR 2.4 and 1.0](figures/cvar.svg)

*Figure 1. Two distributions on a 1 to 5 scale with the same mean. The dark part of each is its
worst 20% of probability mass; its average is $`\mathrm{CVaR}_{0.2}`$, 2.4 for the first and 1.0
for the second. A ranking by the mean cannot tell them apart.*

The answer has six parts.

**Distributions (H1).** The Frank-Hall threshold SVM gives the best log loss of the four
distributional models on all five MovieLens test folds ($`1.250`$ against $`1.279`$ to $`1.301`$). Its
Brier score for $`\Pr(r \le 2)`$ beats the ordinal logit by $`0.0049`$ (95% CI $`[0.0041, 0.0057]`$).
It is not non-inferior to matrix factorisation with a Gaussian noise model: it is worse by
$`0.0014`$ (CI $`[0.0004, 0.0024]`$), and the upper bound passes the $`0.002`$ margin. H1 therefore
holds for one of its two comparators.

**Risk-aware ranking (H2).** Not supported. CVaR ranking changed the bad-hit rate by $`+0.0005`$
(CI $`[-0.0010, +0.0020]`$) and cost $`0.0035`$ in NDCG@10. On the four folds where a CVaR level was
chosen, it reorders 92% of the users' lists but changes the number of disliked items in the top
10 for only 11.5% of them, about as often for the worse (5.7%) as for the better (5.9%).

**Why.** Three of the four models cannot rank by risk at all: for any model with one score per
pair, CVaR ranking is exactly mean ranking (Proposition 8). For the fourth, the synthetic study
shows that a better tail ranking exists only when items differ in the shape of their rating
distributions, that it is worth little (the oracle lowers the true dislike share from 1.76% to
1.60%), and that the SVM's CVaR estimation error, about $`0.23`$ rating points at $`\alpha = 0.1`$,
is far larger than the differences it would need to resolve (Corollary 3).

**Guarantee (H3).** Supported on the Jester dense block: conformal risk control kept the realised
dislike rate at $`0.0496`$, $`0.0996`$ and $`0.1497`$ for targets $`0.05`$, $`0.10`$ and $`0.15`$.

**When the guarantee breaks.** In a synthetic world where users rate what they like, the same
rule calibrated on observed ratings keeps the observed rate at target while the true rate on the
unseen catalogue is 2 to 2.5 times the target. On MovieLens the guarantee covers only items users
chose to rate (Proposition 9).

**The original notebook.** With its bugs fixed, its recommender returns 447 to 543 distinct
top-10 lists per fold instead of one, and recalls fewer liked films than popularity on every fold
($`0.080`$ against $`0.136`$).

## 2. Data, protocols and models

**MovieLens 100k** is used through its official folds u1 to u5 (80/20, disjoint test sets). A
dislike is a rating $`r \le 2`$, 17.5% of all ratings. Protocol P1 ranks each user's rated test
items and keeps users with more than 10 of them (2,311 user-fold pairs, 844 users). Protocol P2
ranks the full catalogue. Ties are scored by their exact expectation over random tie orders.

**Jester dataset 1** is split by user, 80/20 with seed 0. The ten jokes rated by 99.9% of users
form the dense block, and a dislike is a rating $`r \le -5`$ (28.5% of test ratings). For a test
user, the other 90 jokes are the input and the ten dense-block ratings are the targets.

**Models.** The Frank-Hall SVM fits one linear SVM per threshold on one-hot user and item
indicators plus out-of-fold side features, with cross-fitted Platt calibration and rearrangement.
SVOR learns one shared score with a cumulative-logit calibration. The ordinal logit and matrix
factorisation with Gaussian noise (noise scale from out-of-fold residuals) complete the four.
Every configuration and the CVaR level $`\alpha^{\star}`$ were chosen on a 10% validation split
inside uX.base (`results/development.md`).

## 3. Results

### 3.1 Rating distributions (H1)

Source `experiments/main.py`, output `results/main.md`. Mean over the five test folds, with
[min, max] for log loss. The Brier and ECE columns score the dislike probability $`\Pr(r \le 2)`$.

| model | log loss | RMSE | Brier | ECE |
|---|---|---|---|---|
| Frank-Hall SVM | **1.2496** [1.2425, 1.2553] | 0.9333 | 0.1137 | 0.0127 |
| SVOR | 1.2783 [1.2757, 1.2804] | 0.9316 | 0.1148 | 0.0095 |
| MF + Gaussian noise | 1.2786 [1.2729, 1.2866] | **0.9173** | **0.1123** | 0.0156 |
| ordinal logit | 1.3007 [1.2980, 1.3038] | 0.9536 | 0.1186 | 0.0092 |

The preregistered tests pool the folds, bootstrap over 943 users and apply Holm's correction.


| comparison | Brier difference (SVM - other) | 95% CI | Holm p | non-inferior at 0.002 |
|---|---|---|---|---|
| ordinal logit | -0.0049 | [-0.0057, -0.0041] | 0.0004 | yes |
| MF + Gaussian noise | +0.0014 | [+0.0004, +0.0024] | 0.24 | no |

The two scores disagree for a reason. Log loss scores the whole five-level distribution, Brier
only the event $`r \le 2`$. The threshold SVM fits each threshold separately and so captures the shape
of the distribution better; the MF model's mean is more accurate (lower RMSE), and with a fitted
noise scale that is enough for the single event $`\Pr(r \le 2)`$. All four models are close to
calibrated for that event (mean ECE at most 0.016).

### 3.2 Risk-aware ranking (H2)

The comparison is the Frank-Hall SVM ranked by $`\mathrm{CVaR}_{\alpha^{\star}}`$ against the same
model ranked by its mean, under protocol P1 with 844 users. The chosen levels were
$`\alpha^{\star} = 0.2, 0.2, 0.5, 0.2`$ on u1 to u4; on u5 no level helped on validation, so the
mean ranking was kept.


| quantity | estimate | 95% CI | test | Holm p |
|---|---|---|---|---|
| change in bad-hit@10 | +0.0005 | [-0.0010, +0.0020] | Wilcoxon, less than 0 | 0.55 |
| change in NDCG@10 | -0.0035 | [-0.0052, -0.0017] | bootstrap, above -0.01 | 0.0004 |

H2 needs both; the first fails. No fold shows a reduction distinguishable from zero (per-fold
estimates $`-0.0006`$ to $`+0.0007`$, unadjusted $`p \ge 0.35`$, `results/main.md`), and no other ranker
does better descriptively: every CVaR level and
every dislike penalty gives a bad-hit rate between 0.0772 and 0.0779 against 0.0776 for the mean.
Over the full catalogue (P2) CVaR ranking lowers recall@10 slightly in three of four folds and
raises catalogue coverage by 0.2 to 0.8 points.

The power statement in the preregistration said a true effect of the size seen on validation
(-0.0019) could go undetected. The test estimate is +0.0005 with an upper confidence bound of
+0.0020 and a lower bound of -0.0010, so it rules out a reduction larger than 0.001, about half
the validation estimate. The validation estimate did not replicate.

![Change in NDCG@10 and bad-hit rate@10 against mean ranking for every CVaR level and penalty](figures/risk_return.svg)

*Figure 2. Every CVaR level and every dislike penalty against mean ranking under P1, pooled over
the five test folds, with 95% bootstrap intervals over users. These points are descriptive; the
preregistered test used the level chosen on validation in each fold. All intervals for the bad-hit rate contain zero, and
the NDCG cost grows as $`\alpha`$ falls. Made by `experiments/figures.py`.*

### 3.3 Why risk-aware ranking does not help here

**Most models cannot do it.** If every predictive distribution is a shift of one shape,
$`F_i(v_j) = \Psi((\theta_j - m_i)/s)`$, then the mean, every $`\mathrm{CVaR}_\alpha`$ and every
$`\Pr(r \le t)`$ order items the same way (docs/theory.md, Proposition 8). The ordinal logit, SVOR and the Gaussian MF model
all have this form. The development run confirms it: for those three models, every CVaR level
and penalty gave a change of exactly 0 (`results/development.md`). Only a model whose
distribution shape varies across items, such as the threshold SVM, can test H2.

**The truth has to reward it, and in a realistic world it barely does.** The script
`experiments/synthetic_study.py` (output `results/synthetic.md`) fits a cumulative-logit world to u1.base, where
the true distribution of every pair is known. With one noise scale for all pairs, the oracle
mean and oracle CVaR lists are identical (Proposition 8 again). With one scale per item (items
differ in how polarising they are), the oracle $`\mathrm{CVaR}_{0.1}`$ list lowers the true dislike share of a
top-10 list from 1.76% to 1.60% under random missingness, at 0.018 rating points of mean.

**The learned tail is too noisy to find that gain.** In the same world, the threshold SVM's
$`\mathrm{CVaR}_{0.1}`$ is off by $`0.23`$ rating points on average over the unseen catalogue; its CVaR rankings
raise the true dislike share (2.88% for the mean, 3.03% at $`\alpha = 0.1`$, 2.92% at $`\alpha = 0.2`$). Corollary 3
guarantees the right CVaR order for items whose CVaR differ by more than $`2e/\alpha`$, with $`e`$ a
bound on every item's $`W_1`$ error. Here the average $`W_1`$ error alone is $`0.18`$, so at
$`\alpha = 0.2`$ the guarantee needs CVaR gaps of at least $`1.8`$ rating points on a 1 to 5 scale.
Theorem 2's bound $`\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \rvert \le W_1(P, Q)/\alpha`$
held for every pair checked, with no violation over 300 users, all their unseen items that occur
in training, two levels, four models and eight world draws; the errors used about a quarter of
the bound on average.

**There is little left to remove.** Mean ranking with the SVM already gives a bad-hit rate of
7.8% on P1, against a 17.5% base rate of dislikes.

### 3.4 Conformal risk control on Jester (H3)

Source `experiments/jester_crc.py --stage test`, output `results/jester_test.md`. There are
14,672 test users with all ten jokes rated (12 dropped) and 500 random 50/50 calibration and
evaluation splits. A joke is recommended when its predicted dislike probability is below
$`1 - \lambda`$.

| target $`\varepsilon`$ | rule | mean realised risk | 95% range over splits | jokes kept (of 10) |
|---|---|---|---|---|
| 0.05 | conformal | 0.0496 | [0.0470, 0.0527] | 4.04 |
| 0.05 | plug-in | 0.0513 | [0.0496, 0.0532] | 4.13 |
| 0.10 | conformal | 0.0996 | [0.0959, 0.1036] | 6.12 |
| 0.10 | plug-in | 0.0995 | [0.0971, 0.1020] | 6.12 |
| 0.15 | conformal | 0.1497 | [0.1448, 0.1545] | 7.58 |
| 0.15 | plug-in | 0.1489 | [0.1459, 0.1518] | 7.56 |
| any | fixed $`\lambda = 0.5`$ | 0.1937 | [0.1909, 0.1963] | 8.56 |

The guarantee is on the mean over splits; each mean is below its target (Monte Carlo standard
error at most 0.0001), so H3 holds. Because the SVM's probabilities are well calibrated on this
block (ECE 0.008), the plug-in rule, which trusts them, lands almost at the same place; at
$`\varepsilon = 0.05`$ it overshoots slightly ($`0.0513`$). The conformal rule needs no calibration to hold, which
is the property worth having when the model changes. A fixed rule, which recommends a joke when its dislike probability is below $`0.5`$,
gives a dislike rate of 19%.

### 3.5 When the guarantee does not carry over

Source `experiments/crc_synthetic.py`, output `results/crc_synthetic.md`. In the synthetic world, a
practitioner calibrates on each user's held-out rated items; what matters is the dislike rate on
the whole unseen catalogue.

| missingness | $`\varepsilon`$ | observed risk | true catalogue risk |
|---|---|---|---|
| at random | 0.02 | 0.0152 | 0.0163 |
| at random | 0.05 | 0.0453 | 0.0458 |
| at random | 0.10 | 0.0958 | 0.0943 |
| self-selected | 0.02 | 0.0151 | 0.0400 |
| self-selected | 0.05 | 0.0455 | 0.1271 |
| self-selected | 0.10 | 0.0791 | 0.2082 |

At random, the observed loss is an unbiased stand-in for the catalogue risk and the guarantee
carries over (Proposition 9). When users rate what they like, the rule meets its target on what
it can see and misses it two to two and a half times on what it cannot. MovieLens ratings are of
this second kind, so a conformal guarantee there certifies only the rated items.

![Realised dislike rate against target on Jester, and observed and true risk in the synthetic world](figures/guarantee.svg)

*Figure 3. Left, mean realised dislike rate over 500 splits against the target on Jester, with
the 95% range over splits; the conformal and plug-in rules lie on the diagonal. Right, the
synthetic world: risk measured on held-out rated items (open circles) and true risk on the unseen
catalogue (lines), when ratings are missing at random and when users choose what to rate.*

### 3.6 The original notebook, fixed

Source `experiments/legacy_rerun.py`, output `results/legacy_rerun.md`. The original model, an
RBF SVM that tells rated from unrated pairs, is run with errata A1, A3, B1, B2, B3 and B5 fixed
under protocol P2.


| method | recall@10 | NDCG@10 | catalogue coverage |
|---|---|---|---|
| original RBF SVM, fixed | 0.0801 | 0.1049 | 0.161 |
| popularity | 0.1362 | 0.1981 | 0.040 |
| biased MF | 0.0747 | 0.1445 | 0.117 |

Once it scores with the right timestamp scale, the original model stops recommending the same
five films to everyone: it gives 447 to 543 distinct top-10 lists over 943 users per fold. It
still recalls fewer held-out liked films than ranking by popularity, on every fold (0.078 to
0.083 against 0.118 to 0.146). Its claim to beat popularity does not survive the fix. It does
better than the rating models under P2 because it learns which films get rated, which is what
P2 rewards.

## 4. Discussion

The SVM side of the project works as intended: cross-fitted calibration and rearrangement give a
threshold SVM with the best log loss of the four models, and its dislike probabilities are close
to calibrated (ECE 0.013), though the ordinal logit and SVOR have lower ECE (0.009 and 0.010).
The risk side does not. On MovieLens 100k, ranking by the lower tail is either identical to
ranking by the mean (single-index models, by a theorem) or a noisy reshuffle of it (the threshold
SVM). The synthetic study locates the failure: the available gain is small even when the truth
is built to contain it, and the estimation error of a tail functional is several times larger.
Making CVaR ranking pay would take models with real information about per-item rating shape
(for example item-level dispersion learned from many ratings per item) and much more data per
item than ML-100k gives.

Conformal risk control gives exactly what it promises when its assumptions hold, and the Jester
block is one of the rare public datasets where they do. Its main practical risk is the loss
observability condition: on data where users choose what to rate, an empirical check of the
guarantee looks fine and the real exposure is several times worse. A check would need data with
random exposure (Coat, Yahoo! R3) or known propensities.

## 5. Limitations

H2 rests on one dataset, and a small one with 943 users. A linear SVM on one-hot and side
features is one point in the space of models, and a model with explicit per-item variance might
behave differently. The level $`\alpha^{\star}`$ was chosen on about 260 validation users per fold,
a noisy choice: the validation estimate was $`-0.0019`$ and the test estimate $`+0.0005`$.

The synthetic world is built from a matrix-factorisation mean, which favours MF-like models, and
its self-selection strength $`\rho`$ is an assumption, not an estimate. Jester's dislike cut ($`-5`$)
and the grid of targets are our choices, fixed before test data were used. P1 ranks only rated
items, so its bad-hit rate is not the exposure a deployed recommender has.

The step 4 baseline results on the test folds were known before the preregistration. The
$`\mathbb{E}[X] - \lambda \, \mathrm{sd}(X)`$ ranker named in the roadmap was not run; the dislike
penalty took its place before the preregistration. Unlike CVaR, the standard deviation is not
monotone in first-order dominance, so Proposition 8 does not cover it.

## 6. Deviations from the preregistration

None. After the test analyses, only the wording of the documents and the layout of two generated
result pages changed.

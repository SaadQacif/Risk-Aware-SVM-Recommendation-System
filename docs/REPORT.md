# Report

This is the write-up of the preregistered study in [`PREREGISTRATION.md`](../PREREGISTRATION.md). Every number below is
read from a file in [`results/`](../results/), made by the script named next to it. Proofs are in
[`docs/theory.md`](theory.md).

## 1. Question and principal empirical findings

Can an ordinal SVM, turned into a predictive distribution over a user's rating, rank items by a
lower-tail risk measure, $`\mathrm{CVaR}_\alpha`$, so that fewer disliked items reach a top-10 list, at a small cost
in ranking accuracy? And can conformal risk control give a finite-sample guarantee on the number
of disliked recommended items per candidate item?

![Two rating distributions with mean 3.0 and lower-tail CVaR 2.4 and 1.0](figures/cvar.svg)

*Figure 1. Two distributions on a 1 to 5 scale with the same mean. The dark part of each is its
worst 20% of probability mass; its average is $`\mathrm{CVaR}_{0.2}`$, 2.4 for the first and 1.0
for the second. A ranking by the mean cannot tell them apart.*

The answer has seven parts.

**Distributions (H1).** The [Frank-Hall](https://doi.org/10.1007/3-540-44795-4_13) threshold SVM gives the best log loss of the four
distributional models on all five MovieLens test folds ($`1.250`$ against $`1.279`$ to $`1.301`$). Its
Brier score for $`\Pr(r \le 2)`$ beats the ordinal logit by $`0.0049`$ (95% CI $`[0.0041, 0.0058]`$).
It is not non-inferior to matrix factorisation with a Gaussian noise model: it is worse by
$`0.0013`$ (CI $`[0.0003, 0.0024]`$), and the upper bound passes the $`0.002`$ margin. H1 therefore
holds for one of its two comparators.

**Risk-aware ranking (H2).** Not supported. CVaR ranking changed the bad-hit rate by $`+0.0002`$
(CI $`[-0.0012, +0.0017]`$) and cost $`0.0038`$ in NDCG@10. On the four folds where a CVaR level was
chosen, it reorders 91% of the users' lists but changes the number of disliked items in the top
10 for only 11.3% of them, about as often for the worse (5.6%) as for the better (5.8%). Ranking
directly by the predicted dislike probability, the rule that minimises expected dislikes
(Proposition 10), lowers the bad-hit rate by 0.001 at a cost of 0.008 in NDCG@10.

**Why.** Three of the four models cannot rank by risk at all: their predicted distributions are
shifts of one shape, and for such a family CVaR ranking is exactly mean ranking (Proposition 8). For the fourth, the synthetic study
shows that a better tail ranking exists only when items differ in the shape of their rating
distributions, that it is worth little (the oracle lowers the true dislike share from 1.76% to
1.60%, and no list can go below 1.59%), and that the SVM's CVaR estimation error, about $`0.22`$ rating points at $`\alpha = 0.1`$,
is far larger than the differences it would need to resolve (Corollary 3).

**Guarantee (H3).** Supported on the Jester dense block: conformal risk control kept the number
of disliked recommended jokes per candidate joke at $`0.0496`$, $`0.0996`$ and $`0.1497`$ for
targets $`0.05`$, $`0.10`$ and $`0.15`$. Among the jokes kept, the dislike share is 12%, 16% and
20%, against a base rate of 28.5%; that share is reported, not controlled.

**When the guarantee breaks.** In a synthetic world where users rate what they like, the same
rule calibrated on observed ratings keeps the observed rate at target while the realised rate on
the catalogue is 2.1 and 2.6 times the target at the two targets where the rule binds, and more
when self-selection is stronger. On MovieLens the guarantee covers only items users chose to rate
(Proposition 9).

**Random exposure (H4).** On Coat, where every user also rated 16 coats picked at random,
conformal risk control calibrated and evaluated on the random coats meets every target. Calibrated
on coats the users chose to rate and applied to random coats, it exceeds the 0.15 target
($`0.1728`$, 95% CI of the excess $`[+0.0045, +0.0429]`$, Holm $`p = 0.023`$), so the guarantee
does not carry over at every level, as preregistered in [`docs/PREREGISTRATION_COAT.md`](PREREGISTRATION_COAT.md). At the
two smaller targets the excess is not distinguishable from zero.

**The first model.** The project's first model, an RBF SVM that tells rated from unrated pairs,
evaluated under protocol P2, recalls fewer liked films than ranking by popularity on every fold
($`0.080`$ against $`0.136`$).

## 2. Data, protocols and models

**MovieLens 100k** ([Harper and Konstan 2015](https://doi.org/10.1145/2827872)) is used through its official folds u1 to u5 (80/20, disjoint test sets). A
dislike is a rating $`r \le 2`$, 17.5% of all ratings. Protocol P1 ranks each user's rated test
items and keeps users with more than 10 of them (2,311 user-fold pairs, 844 users). Protocol P2
ranks the full catalogue. Ties are scored by their exact expectation over random tie orders.

**Jester dataset 1** ([Goldberg et al. 2001](https://doi.org/10.1023/A:1011419012209)) is split by user, 80/20 with seed 0. The ten jokes rated by 99.9% of users
form the dense block, and a dislike is a rating $`r \le -5`$ (28.5% of test ratings). For a test
user, the other 90 jokes are the input and the ten dense-block ratings are the targets.

**Models.** The Frank-Hall SVM ([Frank and Hall 2001](https://doi.org/10.1007/3-540-44795-4_13)) fits one linear SVM per threshold on one-hot user and item
indicators plus out-of-fold side features, with cross-fitted Platt calibration ([Platt 2000](https://ei.is.mpg.de/publications/974)) and rearrangement ([Chernozhukov et al. 2009](https://doi.org/10.1093/biomet/asp030)).
SVOR ([Chu and Keerthi 2007](https://doi.org/10.1162/neco.2007.19.3.792)) learns one shared score with a cumulative-logit calibration. The ordinal logit ([McCullagh 1980](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x)) and matrix
factorisation with Gaussian noise ([Koren et al. 2009](https://doi.org/10.1109/MC.2009.263)) (noise scale from out-of-fold residuals) complete the four.
Every configuration and the CVaR level $`\alpha^{\star}`$ were chosen on a 10% validation split
inside uX.base ([`results/development.md`](../results/development.md)).

## 3. Results

### 3.1 Rating distributions (H1)

Source [`experiments/main.py`](../experiments/main.py), output [`results/main.md`](../results/main.md). Mean over the five test folds, with
[min, max] for log loss. The Brier and ECE columns score the dislike probability $`\Pr(r \le 2)`$.

| model | log loss | RMSE | Brier | ECE |
|---|---|---|---|---|
| Frank-Hall SVM | **1.2496** [1.2424, 1.2549] | 0.9330 | 0.1137 | 0.0115 |
| SVOR | 1.2776 [1.2751, 1.2796] | 0.9311 | 0.1147 | **0.0081** |
| MF + Gaussian noise | 1.2786 [1.2729, 1.2866] | **0.9173** | **0.1123** | 0.0156 |
| ordinal logit | 1.3007 [1.2980, 1.3038] | 0.9536 | 0.1186 | 0.0092 |

The preregistered tests pool the folds, bootstrap over 943 users and apply Holm's correction ([Holm 1979](https://www.jstor.org/stable/4615733)).

| comparison | Brier difference (SVM - other) | 95% CI | Holm p | non-inferior at 0.002 |
|---|---|---|---|---|
| ordinal logit | -0.0049 | [-0.0058, -0.0041] | 0.0004 | yes |
| MF + Gaussian noise | +0.0013 | [+0.0003, +0.0024] | 0.21 | no |

The two scores disagree for a reason. Log loss scores the whole five-level distribution, Brier
only the event $`r \le 2`$. The threshold SVM fits each threshold separately and so captures the shape
of the distribution better; the MF model's mean is more accurate (lower RMSE), and with a fitted
noise scale that is enough for the single event $`\Pr(r \le 2)`$. All four models are close to
calibrated for that event (mean ECE at most 0.016).

### 3.2 Risk-aware ranking (H2)

The comparison is the Frank-Hall SVM ranked by $`\mathrm{CVaR}_{\alpha^{\star}}`$ against the same
model ranked by its mean, under protocol P1 with 844 users. The chosen levels were
$`\alpha^{\star} = 0.1, 0.2, 0.5, 0.3`$ on u1 to u4; on u5 no level helped on validation, so the
mean ranking was kept.


| quantity | estimate | 95% CI | test | Holm p |
|---|---|---|---|---|
| change in bad-hit@10 | +0.0002 | [-0.0012, +0.0017] | Wilcoxon, less than 0 | 0.46 |
| change in NDCG@10 | -0.0038 | [-0.0058, -0.0019] | bootstrap, above -0.01 | 0.0004 |

H2 needs both; the first fails. No fold shows a reduction distinguishable from zero (per-fold
estimates $`-0.0012`$ to $`+0.0011`$, unadjusted $`p \ge 0.13`$, [`results/main.md`](../results/main.md)), and no other ranker
does better descriptively: every CVaR level and
every dislike penalty gives a bad-hit rate between 0.0770 and 0.0781 against 0.0776 for the mean,
and ranking by the dislike probability gives 0.0766. The paired t-test and bootstrap test of the
mean change, which match the estimand more closely than the Wilcoxon signed-rank test ([Wilcoxon 1945](https://doi.org/10.2307/3001968)), give $`p = 0.62`$.
Over the full catalogue (P2) CVaR ranking lowers recall@10 slightly in three of four folds and
raises catalogue coverage by 0.2 to 1.1 points.

The power statement in the preregistration said a true effect of the size seen on validation
could go undetected; it quoted $`-0.0019`$ at $`\alpha = 0.2`$ from the first development run. The
rerun of the development stage gives $`-0.0020`$ at the chosen levels, pooled over the four folds
where a level was chosen. The test estimate is $`+0.0002`$ with a confidence interval of
$`[-0.0012, +0.0017]`$, so it rules out a reduction larger than $`0.0012`$, about 60% of the
validation estimate. The validation estimate did not replicate.

![Change in NDCG@10 and bad-hit rate@10 against mean ranking for every CVaR level and penalty](figures/risk_return.svg)

*Figure 2. Every CVaR level, every dislike penalty and the dislike-probability ranker against mean ranking under P1, pooled over
the five test folds, with 95% bootstrap intervals over users. Each user counts once, with their
change averaged over the folds where they qualify, as in the preregistered tests; the table in
[`results/main.md`](../results/main.md) averages over folds instead, so the two differ slightly (for
$`\mathrm{CVaR}_{0.2}`$, $`+0.0013`$ per user against $`+0.0006`$ per fold). These points are descriptive; the
preregistered test used the level chosen on validation in each fold. All intervals for the bad-hit rate contain zero, and
the NDCG cost grows as $`\alpha`$ falls. Made by [`experiments/figures.py`](../experiments/figures.py).*

### 3.3 Why risk-aware ranking does not help here

**Three of the four models cannot do it.** If every predictive distribution is a shift of one shape,
$`F_i(v_j) = \Psi((\theta_j - m_i)/s)`$, then the mean, every $`\mathrm{CVaR}_\alpha`$ and every
$`\Pr(r \le t)`$ order items the same way (docs/theory.md, Proposition 8). The ordinal logit, SVOR and the Gaussian MF model
all have this form. The development run confirms it: for those three models, every CVaR level
and penalty gave a change of exactly 0 ([`results/development.md`](../results/development.md)). Only a model whose
distribution shape varies across items, such as the threshold SVM, can test H2.

**The truth has to reward it, and in a realistic world it barely does.** The script
[`experiments/synthetic_study.py`](../experiments/synthetic_study.py) (output [`results/synthetic.md`](../results/synthetic.md)) fits a cumulative-logit world to u1.base, where
the true distribution of every pair is known. With one noise scale for all pairs, the oracle
mean and oracle CVaR lists are identical (Proposition 8 again). With one scale per item (items
differ in how polarising they are), the oracle $`\mathrm{CVaR}_{0.1}`$ list lowers the true dislike share of a
top-10 list from 1.76% to 1.60% under random missingness, at 0.018 rating points of mean. The
best possible list for this criterion ranks by the true dislike probability (Proposition 10) and
reaches 1.59%, so the oracle CVaR list is close to optimal: the whole attainable gain is about
0.17 points of dislike share.

**The learned tail is too noisy to find that gain.** In the same world, the threshold SVM's
$`\mathrm{CVaR}_{0.1}`$ is off by $`0.22`$ rating points on average over the unseen catalogue. Its
CVaR rankings raise the true dislike share (2.89% for the mean, 3.01% at $`\alpha = 0.1`$, 2.91% at
$`\alpha = 0.2`$), and ranking by its own dislike probability gives 2.89%, no better than the mean.
Corollary 3 guarantees the right CVaR order for items whose CVaR differ by more than
$`2e/\alpha`$, with $`e`$ a bound on every item's $`W_1`$ error. Such a bound is at least the average
error, which is $`0.18`$ here, so at $`\alpha = 0.2`$ the guarantee needs CVaR gaps of at least
$`1.8`$ rating points on a 1 to 5 scale.
Theorem 2's bound $`\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \rvert \le W_1(P, Q)/\alpha`$
held for every pair checked, with no violation over 300 users, all their unseen items that occur
in training, two levels, four models and eight world draws; the errors used about a quarter of
the bound on average.

**There is little left to remove.** Mean ranking with the SVM already gives a bad-hit rate of
7.8% on P1, against a 17.5% base rate of dislikes.

### 3.4 Conformal risk control on Jester (H3)

Source `experiments/jester_crc.py --stage test`, output [`results/jester_test.md`](../results/jester_test.md). There are
14,672 test users with all ten jokes rated (12 dropped) and 500 random 50/50 calibration and
evaluation splits. A joke is recommended when its predicted dislike probability is below
$`1 - \lambda`$.

The loss that conformal risk control bounds is the number of disliked recommended jokes divided
by the ten candidates, a harmful exposure per candidate. It is not the share of recommended jokes
that are disliked, which the table reports beside it, together with the set size.

| target $`\varepsilon`$ | rule | exposure per candidate | 95% range over splits | jokes kept (of 10) | dislike share among kept | users with no joke kept |
|---|---|---|---|---|---|---|
| 0.05 | conformal | 0.0496 | [0.0470, 0.0527] | 4.04 | 0.123 | 0.180 |
| 0.05 | plug-in | 0.0513 | [0.0496, 0.0532] | 4.13 | 0.124 | 0.174 |
| 0.10 | conformal | 0.0996 | [0.0959, 0.1036] | 6.12 | 0.163 | 0.081 |
| 0.10 | plug-in | 0.0995 | [0.0971, 0.1020] | 6.12 | 0.163 | 0.082 |
| 0.15 | conformal | 0.1497 | [0.1448, 0.1545] | 7.58 | 0.198 | 0.037 |
| 0.15 | plug-in | 0.1489 | [0.1459, 0.1518] | 7.56 | 0.197 | 0.037 |
| any | fixed $`\lambda = 0.5`$ | 0.1937 | [0.1909, 0.1963] | 8.56 | 0.226 | 0.016 |

The guarantee is on the mean exposure over splits; each mean is below its target (Monte Carlo
standard error at most 0.0001), so H3 holds. Because the SVM's probabilities are well calibrated
on this block (ECE 0.008), the plug-in rule, which trusts them, lands almost at the same place;
at $`\varepsilon = 0.05`$ it overshoots slightly ($`0.0513`$). The conformal rule needs no
calibration to hold, which is the property worth having when the model changes. The base rate of
dislikes in the block is 0.285, so at the 0.05 target the kept jokes are disliked at 12%, less
than half the base rate, at the cost of an empty list for 18% of users. Controlling the dislike
share among the kept jokes, rather than the exposure, needs a different procedure, for instance
Learn then Test ([Angelopoulos et al. 2025](https://doi.org/10.1214/24-AOAS1998)), which tests a family of thresholds for a risk that is
not monotone in $`\lambda`$.

### 3.5 When the guarantee does not carry over

Source [`experiments/crc_synthetic.py`](../experiments/crc_synthetic.py), output [`results/crc_synthetic.md`](../results/crc_synthetic.md). In the synthetic world, a
practitioner calibrates on each user's held-out rated items, and what matters is the exposure on
the user's whole catalogue. Two catalogue quantities are reported: the realised risk, with the
ratings that exist in the simulated world, observed or not, and the fresh risk, for a newly drawn
rating. Self-selection makes an item with rating $`r`$ more likely to be rated by a factor
$`\rho_r^{\gamma}`$, with $`\rho = (1, 1.5, 2.5, 4, 6)`$; $`\gamma = 1`$ is the setting fixed before the
test analyses, and $`\gamma = 0.5`$ and $`2`$ bracket it.

| missingness | $`\varepsilon`$ | observed risk | realised catalogue risk | fresh catalogue risk |
|---|---|---|---|---|
| at random | 0.02 | 0.0152 | 0.0163 | 0.0163 |
| at random | 0.05 | 0.0454 | 0.0461 | 0.0458 |
| at random | 0.10 | 0.0958 | 0.0946 | 0.0943 |
| self-selected, $`\gamma = 0.5`$ | 0.05 | 0.0456 | 0.0770 | 0.0753 |
| self-selected, $`\gamma = 1`$ | 0.02 | 0.0151 | 0.0415 | 0.0399 |
| self-selected, $`\gamma = 1`$ | 0.05 | 0.0455 | 0.1313 | 0.1271 |
| self-selected, $`\gamma = 1`$ | 0.10 | 0.0791 | 0.2143 | 0.2082 |
| self-selected, $`\gamma = 2`$ | 0.02 | 0.0149 | 0.1263 | 0.1209 |
| self-selected, $`\gamma = 2`$ | 0.05 | 0.0327 | 0.2182 | 0.2088 |
| self-selected, $`\gamma = 2`$ | 0.10 | 0.0327 | 0.2182 | 0.2088 |

At random, the observed loss is an unbiased stand-in for the realised catalogue risk and the
guarantee carries over (Proposition 9). When users rate what they like, the rule meets its target
on what it can see and misses it on what it cannot. Where the constraint binds, the realised risk
is up to 1.7 times the target at $`\gamma = 0.5`$, 2.1 and 2.6 times at $`\gamma = 1`$ (targets 0.02
and 0.05) and 6.3 times at $`\gamma = 2`$ (target 0.02). In the other three settings the observed
risk of recommending everything is already below the target ($`0.079`$ at $`\gamma = 1`$, $`0.033`$ at
$`\gamma = 2`$), so the rule recommends essentially every item ($`\hat\lambda \le 0.001`$) and the
ratios (2.1 at $`\gamma = 1`$ and target 0.10; 4.4 and 2.2 at $`\gamma = 2`$ and targets 0.05 and
0.10) measure a constraint that does not bind. Proposition 9(b) explains the direction: in this
world the selection weight includes item popularity, so the uniform condition fails for almost
every user, but the disliked items are held out less often than the average item for every user
([`results/selection_condition.md`](../results/selection_condition.md)). The realised risk sits slightly above the fresh one,
because the ratings that were never observed lean low. MovieLens ratings are of this second kind,
so a conformal guarantee there certifies only the rated items.

![Dislikes per candidate and dislike share of kept jokes on Jester, and catalogue risk in the synthetic world](figures/guarantee.svg)

*Figure 3. Left, the guaranteed quantity on Jester: mean disliked recommended jokes per candidate
joke over 500 splits, with the 95% range over splits. Middle, the dislike share among the jokes
kept, which the guarantee does not control. Right, the synthetic world at $`\gamma = 1`$: realised
catalogue risk (solid), fresh risk (dashed) and risk on held-out rated items (open circles), when
ratings are missing at random and when users choose what to rate.*

### 3.6 Random exposure on Coat (H4)

Source [`experiments/coat_crc.py`](../experiments/coat_crc.py), output [`results/coat.md`](../results/coat.md), preregistered in
[`docs/PREREGISTRATION_COAT.md`](PREREGISTRATION_COAT.md) before the data were downloaded. Coat ([Schnabel et al.
2016](https://proceedings.mlr.press/v48/schnabel16.html)) has 290 users and 300 coats; each user rated 24 coats they chose while shopping and
16 coats picked at random from the whole catalogue. For each user 8 of the 24 chosen coats are
held out, and the threshold SVM ($`C = 0.01`$ by validation on the chosen coats) is fitted on the
other 16. The random coats are read only after the model is fixed.

Users dislike 47.5% of the held-out chosen coats and 59.9% of the random ones. The model,
trained on chosen coats, predicts 49.4% and 53.2%: it is close on the kind of coat it was trained
on and too optimistic on random ones (ECE 0.041 and 0.068).

| target $`\varepsilon`$ | calibrated and evaluated on random coats (H4a) | calibrated on chosen, evaluated on random (H4b) | risk / target | 95% CI of the excess | Holm p |
|---|---|---|---|---|---|
| 0.05 | 0.0436 | 0.0431 | 0.86 | [-0.0168, +0.0034] | 0.92 |
| 0.10 | 0.0939 | 0.1058 | 1.06 | [-0.0084, +0.0272] | 0.36 |
| 0.15 | 0.1439 | 0.1728 | 1.15 | [+0.0045, +0.0429] | 0.023 |

Where the calibration users face the same exposure as the new user, the rule meets each target
(Monte Carlo standard error at most 0.0007), so H4a holds. Calibrated on chosen coats, the rule
exceeds the target at 0.15, so it does not control the random-exposure risk at every level and
H4b holds. At 0.05 and 0.10 the excess is $`-0.0069`$ and $`+0.0058`$ and both intervals contain
zero, so the data do not settle its sign there; Proposition 9(b) allows either sign when the
choice of items depends on their covariates, and Coat's users chose coats while browsing by
facets. The H4b column calibrates and evaluates on the same 290 users, on different coats. With
calibration and evaluation users split 50/50 over the same 500 splits, the random-exposure risk
is 0.0394, 0.1039 and 0.1691, and leaving out the 243 random pairs that the model was fitted on
gives 0.0444, 0.1095 and 0.1774. At the 0.15 target the rule
keeps 7.3 of the 16 random coats, 38% of which the user dislikes.

Ranking the 16 random coats is descriptive. $`\mathrm{CVaR}_{0.2}`$ raises the share of disliked
coats in the top five from 0.448 to 0.463 (change $`+0.015`$, CI $`[+0.006, +0.025]`$), and ranking
by the dislike probability does not beat the mean ($`+0.007`$, CI $`[-0.001, +0.015]`$). On random
exposure the model's tail is less reliable than its mean, as on MovieLens.

### 3.7 The first model under protocol P2

Source [`experiments/legacy_rerun.py`](../experiments/legacy_rerun.py), output [`results/legacy_rerun.md`](../results/legacy_rerun.md). The original model, an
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
to calibrated (ECE 0.012), though the ordinal logit and SVOR have lower ECE (0.009 and 0.008).
The risk side does not. On MovieLens 100k, ranking by the lower tail is either identical to
ranking by the mean (models whose distributions are shifts of one shape, by a theorem) or a noisy reshuffle of it (the threshold
SVM). The synthetic study locates the failure: the available gain is small even when the truth
is built to contain it, and the estimation error of a tail functional is several times larger.
Making CVaR ranking pay would take models with real information about per-item rating shape
(for example item-level dispersion learned from many ratings per item) and much more data per
item than ML-100k gives.

Conformal risk control gives exactly what it promises when its assumptions hold, and the Jester
block is one of the rare public datasets where they do. What it promises is a bound on the
expected exposure per candidate item, not on the dislike share of the list a user sees; bounding
that share needs another procedure. Its main practical risk is the loss
observability condition: on data where users choose what to rate, an empirical check of the
guarantee looks fine and the real exposure can be several times worse. On Coat, the one dataset
here with random exposure, the rule calibrated on chosen items exceeds the largest target on
random items by 15%, a smaller miss than in the synthetic world, and at the smaller targets the
data cannot tell the sign of the miss; Proposition 9(b) says that size and sign depend on how
users choose.

## 5. Limitations

H2 rests on one dataset, and a small one with 943 users. A linear SVM on one-hot and side
features is one point in the space of models, and a model with explicit per-item variance might
behave differently. The level $`\alpha^{\star}`$ was chosen on about 260 validation users per fold,
a noisy choice: the validation estimate at the chosen levels was $`-0.0020`$ and the test estimate
$`+0.0002`$.

The synthetic world is built from a matrix-factorisation mean, which favours MF-like models, and
its self-selection strength is an assumption, not an estimate, though the conclusion holds across
the three strengths tried. Jester's dislike cut ($`-5`$)
and the grid of targets are our choices, fixed before test data were used. P1 ranks only rated
items, so its bad-hit rate is not the exposure a deployed recommender has.

The five official MovieLens training sets overlap, so a rating tested in one fold trains the
models of the others. Pooling with one unit per user handles repeated users but not the
dependence that shared items and overlapping fits induce, so the intervals may be somewhat narrow.

The step 4 baseline results on the test folds were known before the preregistration. The
$`\mathbb{E}[X] - \lambda \, \mathrm{sd}(X)`$ ranker named in the roadmap was not run; the dislike
penalty took its place before the preregistration. Unlike CVaR, the standard deviation is not
monotone in first-order dominance, so Proposition 8 does not cover it.

The study code in `src/rasvm` makes two decisions in floating point that the tailsvm library
now makes exactly: it treats CVaRs that agree to 12 decimals as tied, and it compares the
inflated calibration risk of conformal risk control with the target in floating point.
[`experiments/numerics_audit.py`](../experiments/numerics_audit.py) reruns every step with both
decisions made exactly. Exact ties change 658 of the 59,339 CVaR rankings of the MovieLens, Coat
and synthetic steps, and none of their reported numbers. Of the 42,309 conformal calibrations,
the exact test chooses another threshold in 31, all on Jester and each one grid step (0.001)
away: 18 in the development stage, where no reported number changes, and 13 in the test stage,
all at $`\varepsilon = 0.10`$ and all lower, because the floating point test was slightly stricter
there. This moves the mean exposure at $`\varepsilon = 0.10`$ from 0.0996 to 0.0997 and the upper end of its
range over splits from 0.1036 to 0.1038; every other number is unchanged, and H3 holds either
way. With tailsvm 0.2.1 the script also ranks every CVaR list by the exact pairs of CVaR and mean
(`tailsvm.cvar_rank`, the corollary to Theorem 19), which breaks no tie that the exact values do
not break and merges none that they do. These exact ranks differ from the study's in 2 of the 29
MovieLens rankings, none of the 1,450 Coat rankings, none of the 100 development rankings and
1,912 of the 48,160 synthetic ones, and with them every table and per-user file of those steps is
the same, byte for byte, as in [`results/`](../results): the rows that move are never ones whose
order changes a reported top-10 value. The tables of this report are those of the study code as
preregistered.

## 6. Deviations from the preregistration

One change touches the preregistered analysis. After its first results had been seen, the
calibration step of the two SVM models was changed so that the features are fitted inside each
calibration fold, on the fitting part alone, and calibration labels cannot reach the features the
fold's model is trained on (`rasvm.models.svm.crossfit_designs`, with a test). The development
choices and the test analysis were then rerun with the same code otherwise; no verdict changed,
and every number in this report comes from the rerun. In the same revision CVaR ties became
lexicographic (CVaR first, then the mean) instead of being broken by adding $`10^{-6}`$ times the
mean, which could reverse two CVaRs closer than that.

The Coat analysis has its own preregistration, [`docs/PREREGISTRATION_COAT.md`](PREREGISTRATION_COAT.md), which lists its
changes: before any Coat file was downloaded, the rule for H4b was changed from "above the target
at every level" to "above the target at some level, after Holm's correction", once a test on
synthetic users showed that the sign of the gap is not fixed by theory; after the release was
installed and its structure checked, and before any rating was analysed, the check without the
random coats seen in fitting was added.

Four additions are reported as descriptive or sensitivity results and are not tests of the
preregistered hypotheses: the ranker by dislike probability, tests of the mean change in bad-hit
beside the preregistered Wilcoxon test, the dislike share among recommended jokes on Jester, and,
in the synthetic world, the realised catalogue risk and two further self-selection strengths.

## References

### Datasets

GroupLens Research. [MovieLens 100K](https://grouplens.org/datasets/movielens/100k), with its [terms of use](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt). Cite Harper and Konstan (2015).

Harper, F. M. and Konstan, J. A. (2015). [The MovieLens datasets: history and context](https://doi.org/10.1145/2827872). *ACM Transactions on Interactive Intelligent Systems* 5(4), 1-19.

Goldberg, K. [Jester datasets](https://eigentaste.berkeley.edu/dataset), free for research use with acknowledgement. Cite [Goldberg et al. (2001)](https://doi.org/10.1023/A:1011419012209).

Goldberg, K., Roeder, T., Gupta, D. and Perkins, C. (2001). [Eigentaste: a constant time collaborative filtering algorithm](https://doi.org/10.1023/A:1011419012209). *Information Retrieval* 4(2), 133-151.

### Models and calibration

Frank, E. and Hall, M. (2001). [A simple approach to ordinal classification](https://doi.org/10.1007/3-540-44795-4_13). *ECML 2001*, 145-156.

Chu, W. and Keerthi, S. S. (2007). [Support vector ordinal regression](https://doi.org/10.1162/neco.2007.19.3.792). *Neural Computation* 19(3), 792-815.

McCullagh, P. (1980). [Regression models for ordinal data](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x). *Journal of the Royal Statistical Society, Series B* 42(2), 109-127.

Koren, Y., Bell, R. and Volinsky, C. (2009). [Matrix factorization techniques for recommender systems](https://doi.org/10.1109/MC.2009.263). *Computer* 42(8), 30-37.

Platt, J. C. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In Smola, Bartlett, Schölkopf and Schuurmans (eds.), [*Advances in Large Margin Classifiers*](https://ei.is.mpg.de/publications/974), MIT Press.

Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2009). [Improving point and interval estimators of monotone functions by rearrangement](https://doi.org/10.1093/biomet/asp030). *Biometrika* 96(3), 559-575. Preprint [arXiv:0806.4730](https://arxiv.org/abs/0806.4730).

### Risk measures and conformal risk control

Rockafellar, R. T. and Uryasev, S. (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *Journal of Risk* 2(3), 21-41.

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). *ICLR 2024*. Preprint [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).

Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2025). [Learn then test: calibrating predictive algorithms to achieve risk control](https://doi.org/10.1214/24-AOAS1998). *Annals of Applied Statistics* 19(2), 1641-1662. Preprint [arXiv:2110.01052](https://arxiv.org/abs/2110.01052).

### Data with random exposure

Schnabel, T., Swaminathan, A., Singh, A., Chandak, N. and Joachims, T. (2016). [Recommendations as treatments: debiasing learning and evaluation](https://proceedings.mlr.press/v48/schnabel16.html). *ICML 2016*, PMLR 48. Preprint [arXiv:1602.05352](https://arxiv.org/abs/1602.05352). The Coat data are on the [authors' page](https://www.cs.cornell.edu/~schnabts/mnar/) under CC BY-NC 4.0.

### Statistical tests

Wilcoxon, F. (1945). [Individual comparisons by ranking methods](https://doi.org/10.2307/3001968). *Biometrics Bulletin* 1(6), 80-83.

Holm, S. (1979). [A simple sequentially rejective multiple test procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics* 6(2), 65-70.

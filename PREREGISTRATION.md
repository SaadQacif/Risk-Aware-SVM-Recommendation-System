# Preregistration

Frozen at the commit that adds this file. The test analyses are `experiments/main.py` (MovieLens
u1-u5 test folds) and `experiments/jester_crc.py --stage test` (Jester test users); both refuse to
run without this file. Any change to them after this commit is listed under Deviations below.

## What had been seen before this file was written

- The MovieLens test folds were used once before, in step 4, for the six baseline rating models
  (`results/baselines.md`), including the ordinal logit. Those numbers are known.
- No other model, no ranker and no conformal rule has been evaluated on a MovieLens test fold or on
  a Jester test user. The number of test users with more than 10 test items in each fold (369,
  453, 499, 498, 492) was counted to estimate power; no test rating was read for that.
- To check that `experiments/main.py` runs, it was executed once with each fold's validation split
  standing in for the test fold. That output is a development artefact, not a result.
- Seen and used for every choice below: the development run inside each uX.base
  (`results/development.md`), the Jester development run on training users
  (`results/jester_dev.md`), and a first synthetic run in a world with one noise scale.

## Fixed inputs

- Models and configurations per fold: `results/dev_choices.json`, chosen by validation log loss.
- CVaR level per fold, a* (in `results/dev_choices.json`), chosen on validation by the rule in
  `experiments/development.py`: the largest mean drop in bad-hit@10 among levels whose mean
  NDCG@10 drop is at most 0.01. a* = 0.2, 0.2, 0.5, 0.2 for u1-u4; u5 has a* = 1, meaning no
  level lowered the bad-hit rate on validation, so on u5 the chosen ranker is the mean ranking and
  contributes a difference of 0.
- Jester: dislike = rating <= -5 (28.3% of training users' dense-block ratings), C = 0.01
  (`results/jester_choice.json`). MovieLens: dislike = rating <= 2.
- Everything is refitted once on all of uX.base (Jester: all training users) and scored once.

## Hypotheses, tests and decision rules

Primary tests pool the five MovieLens test folds, which are disjoint, with one unit per user, and
are corrected together by Holm's method at family-wise alpha = 0.05. All p-values are one-sided.
Per-fold results are reported as replication and are not corrected.

**H1 (calibration, non-inferiority).** The Frank-Hall SVM's P(r <= 2) has a Brier score no worse
than that of the ordinal logit and, separately, the Gaussian MF model, by more than 0.002.
Estimate: pooled Brier difference over all test ratings. Test: bootstrap over users (10,000
draws) of the ratio of per-user sums; p = share of draws with difference >= 0.002. H1 holds for a
comparator if its Holm-adjusted p < 0.05. ECE and log loss are reported, not tested.

**H2 (risk-return).** Ranking each user's rated test items by CVaR at the fold's a*, with the
Frank-Hall SVM, lowers bad-hit@10 relative to ranking by the predicted mean, and costs at most
0.01 in NDCG@10. Units: users with more than 10 test items in a fold; a user's difference is the
mean over the folds where they qualify. Tests: (a) Wilcoxon signed-rank, alternative "less", on
the per-user bad-hit differences; (b) bootstrap over users of the mean NDCG difference,
p = share of draws <= -0.01. H2 holds if both are rejected after Holm.

Power, stated in advance. On validation the bad-hit change at a = 0.2 was about -0.0019 with a
per-user standard deviation of about 0.04 (u1, u4). One fold (about 450 users) then has power of
roughly 0.25 to detect it; the pooled test (about 900 users, each averaged over 2-3 folds) has
more, but an effect this small may still go undetected. The confidence interval is the result to
read either way. Models with one score per pair cannot be used here: they rank by CVaR exactly
as by the mean (docs/theory.md, Proposition 8), which the development run confirmed (all
differences 0).

**H3 (finite-sample guarantee).** On Jester test users with all ten dense-block jokes rated,
conformal risk control at eps in {0.05, 0.10, 0.15}, over 500 random 50/50 calibration and
evaluation splits, gives mean realised risk <= eps + 2 * SE, with SE the standard deviation of
the realised risk over splits divided by sqrt(500). H3 holds if this is true for all three eps.
The plug-in and fixed rules are reported for comparison, not tested.

**Planned negative result.** In the synthetic world fitted to u1.base, with self-selected
missingness, the CRC rule calibrated on observed held-out ratings is expected to exceed eps in
true catalogue risk (docs/theory.md, Proposition 9 and the remark after it). Reported, not tested.

## Secondary, descriptive

All rankers (mean, CVaR at each a, dislike penalty) with the Frank-Hall SVM under P1; P2 recall,
NDCG and coverage for the mean and chosen CVaR rankers; distribution metrics for all four models;
the synthetic study in both worlds; the original notebook's recommender with its bugs fixed
(`experiments/legacy_rerun.py`), compared with the step 4 baselines under P2.

## Software

`requirements/constraints.txt`; random seeds are fixed in each script.

## Deviations

None yet. Any change after this commit is listed here with its reason and date.

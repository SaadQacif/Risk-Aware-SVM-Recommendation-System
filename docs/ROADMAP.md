# Roadmap

Research plan for this repository. Hypotheses here are a draft; they are frozen, with margins and
analysis code hash, in `PREREGISTRATION.md` (step 8) before any test fold is used. Anything that
changes after that is reported as a deviation.

Status: all steps done. Results and discussion: `docs/REPORT.md`; preregistration:
`PREREGISTRATION.md`.

## Research question

When an ordinal SVM is turned into a full predictive distribution over a user's rating, are its
lower-tail estimates calibrated well enough that ranking by CVaR, rather than by the mean, lowers
the share of disliked items in a top-10 list at a small, measured cost in ranking accuracy? And
can conformal risk control turn that share into a finite-sample guarantee where the data allow it?

"Disliked" = rating <= 2 on MovieLens (17.5% of all ratings) and a low cut such as rating <= -2.5 on Jester (the exact
cut fixed in the preregistration before any test data is touched).

## Method in one paragraph

Ratings are ordinal (1-5). Following Frank and Hall (2001), fit one SVM per threshold t for
`P(r > t | u, i)`, on sparse one-hot user and item indicators plus side features computed from
training folds only. Calibrate each with cross-fitted Platt or isotonic regression
(Niculescu-Mizil and Caruana 2005), enforce monotonicity across thresholds, and read off a
probability for each rating level. From that distribution compute the mean, `P(r <= 2)`, and
`CVaR_a` (the mean of the worst a-fraction of the rating distribution, Rockafellar and Uryasev
2000), which has an exact closed form for a discrete distribution. Rankers: mean, mean - lambda*std
(the portfolio view of ranking, Wang and Zhu 2009), mean with a `P(r <= 2)` penalty, and `CVaR_a`.
Compare with Chu and Keerthi's support vector ordinal regression as a second SVM variant.

## Hypotheses (to be frozen in a preregistration before test folds are used)

- **H1 Calibration.** On held-out ratings, the cross-fitted ordinal SVM's `P(r <= 2)` has weighted
  ECE and Brier score no worse than ordinal logistic regression and a biased matrix-factorisation
  model with a fitted noise model (non-inferiority margin fixed in advance).
- **H2 Risk-return.** CVaR ranking lowers the bad-hit rate in the top 10 relative to mean ranking,
  while NDCG@10 drops by at most a preset margin. Paired by user, Wilcoxon signed-rank plus
  bootstrap CIs, replicated on each of the five official ML-100k folds, Holm correction.
- **H3 Guarantee.** On the Jester block of 10 jokes rated by 99.9% of users (close to missing at
  random), conformal risk control (Angelopoulos et al. 2024) keeps the realised bad rate at or
  below the target epsilon. On MovieLens, where ratings are missing not at random, we expect and
  will report violations. That is a planned negative result, not a failure to hide.

## Ground truth we can check exactly

A synthetic generator (ordinal probit with latent user and item factors, fitted to ML-100k) gives
the true rating distribution for every pair. That lets us compute exact CVaR, the oracle top-10
under each ranker, and the regret of each learned model, and lets tests check the CVaR code with
rational arithmetic, as in RL-A.

## Evaluation protocol

Two ranking protocols, because a bad recommendation can only be counted where a rating exists.

- **P1, rated items.** For each test user, rank only the items they rated in the test split. Bad-hit
  rate@10 (share of the top 10 with a disliked rating), NDCG@10 with graded gains, and calibration
  are exact here. On MovieLens this conditions on what users chose to rate, so it is biased in a
  direction we cannot measure from these data (missing not at random); on the Jester dense block
  almost every rating exists, so the bias is negligible there.
- **P2, full catalogue.** Rank every item the user has not rated in the training split; Recall@10
  and NDCG@10 against held-out ratings >= 4, coverage and genre entropy. Never sampled metrics
  (Krichene and Rendle 2020). P2 cannot measure the bad-hit rate and is reported for comparability.

Data splits:

- MovieLens: the official u1-u5 folds for all tests, ua/ub (10 held-out ratings per user) as a
  per-user check. Everything that is fitted (features, scalers, SVMs, calibrators) sees `uX.base`
  only. Hyperparameters, CVaR level and risk weights are chosen by inner validation inside
  `uX.base`, never on `uX.test`.
- Jester: users split 80/20 with a fixed seed. Joke statistics come from training users only. For a
  test user, ratings outside the dense block are their observed history; their dense-block ratings
  are the targets and never reach any feature. The disliked cut is fixed in the preregistration.

Ties: every ranking metric is the exact expectation over a uniformly random order of tied items
(McSherry and Najork 2008), so a model that scores everything the same gets the random-ranking
value rather than whatever order the data happened to be stored in.

Risk measures on a discrete rating distribution: `CVaR_a` of the rating is the mean of the worst
a-fraction of probability mass (exact for discrete distributions). For small a many items share
CVaR = 1, so a is chosen from a preset grid on validation data and ties are broken by the mean;
both rules are frozen in the preregistration.

- Metrics: RMSE and MAE (sanity), the P1 and P2 metrics above, weighted ECE and Brier on
  `P(r <= 2)`, with all genre flags used for diversity.
- Baselines (strong ones, per Dacrema et al. 2019): popularity, item mean, user + item biases,
  biased MF (Koren et al. 2009), item kNN, ordinal logistic regression.
- Statistics: per-user paired tests, fold-level replication, effect sizes with CIs, seeds fixed and
  logged, one command reproduces every table.

## Steps

1. [done] Repo scaffold: package layout, pyproject, CI, pinned environment, data download script with
   checksums (MovieLens terms say the data may not be redistributed, so the data stays out of the
   repo), the original notebook archived unchanged under `legacy/` with a short errata note.
2. [done] Data layer: loaders for the official folds and Jester, fold-safe feature builder, tests that
   prove no test rating reaches a training feature.
3. [done] Metrics: NDCG, recall, bad-hit rate, ECE, Brier, exact discrete CVaR, each tested against
   hand-computed cases and properties.
4. [done] Baselines with fold-level results and CIs.
5. [done] Ordinal SVM (threshold decomposition, linear on sparse features), cross-fitted
   calibration, monotonicity fix. SVOR as the second variant. A kernel approximation was not
   added: the linear models already fit in seconds, and validation gave no sign it was needed.
6. [done] Synthetic oracle generator (one noise scale, or one per item), exact distributions,
   tests. The generator is a cumulative logit, not the probit first planned.
7. [done] Risk-aware rankers and risk-return curves on validation folds only
   (`results/development.md`).
8. [done] Preregistration frozen (`PREREGISTRATION.md`).
9. [done] Conformal risk control on the Jester dense block (`results/jester_test.md`);
   missing-not-at-random analysis in the synthetic world (`results/crc_synthetic.md`).
10. [done] Main runs on the test folds, statistics, write-up including what failed
    (`results/main.md`, `docs/REPORT.md`).
11. [done] Errata: the original notebook's recommender re-run with its bugs fixed
    (`results/legacy_rerun.md`).

Possible extension: the Coat dataset (Schnabel et al. 2016), which has
ratings on randomly assigned items and so gives an unbiased check of H2 and H3.

## References

Angelopoulos, Bates, Fisch, Lei, Schuster. Conformal Risk Control. ICLR 2024.
Chu, Keerthi. Support Vector Ordinal Regression. Neural Computation 2007.
Dacrema, Cremonesi, Jannach. Are We Really Making Much Progress? RecSys 2019.
Dietterich. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 1998.
Frank, Hall. A Simple Approach to Ordinal Classification. ECML 2001.
Goldberg, Roeder, Gupta, Perkins. Eigentaste. Information Retrieval 2001.
Harper, Konstan. The MovieLens Datasets. ACM TiiS 2015.
Bengio, Grandvalet. No Unbiased Estimator of the Variance of K-Fold Cross-Validation. JMLR 2004.
Koren, Bell, Volinsky. Matrix Factorization Techniques for Recommender Systems. Computer 2009.
Koren. Factor in the Neighbors: Scalable and Accurate Collaborative Filtering. ACM TKDD 2010.
McCullagh. Regression Models for Ordinal Data. JRSS B 1980.
Krichene, Rendle. On Sampled Metrics for Item Recommendation. KDD 2020.
Kumar, Liang, Ma. Verified Uncertainty Calibration. NeurIPS 2019.
McSherry, Najork. Computing Information Retrieval Performance Measures Efficiently in the Presence of Tied Scores. ECIR 2008.
Nadeau, Bengio. Inference for the Generalization Error. Machine Learning 2003.
Niculescu-Mizil, Caruana. Predicting Good Probabilities with Supervised Learning. ICML 2005.
Platt. Probabilistic Outputs for Support Vector Machines. 1999.
Rockafellar, Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2000.
Schnabel, Swaminathan, Singh, Chandak, Joachims. Recommendations as Treatments. ICML 2016.
Wang, Zhu. Portfolio Theory of Information Retrieval. SIGIR 2009.

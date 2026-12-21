# Roadmap

Research plan for this repository. Hypotheses here are a draft; they are frozen, with margins and
analysis code hash, in `PREREGISTRATION.md` (step 8) before any test fold is used. Anything that
changes after that is reported as a deviation.

Status: step 1 done.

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

- MovieLens: the official u1-u5 folds (and ua/ub for a per-user split check). All features,
  scalers and calibrators fit on `uX.base` only. Full ranking over all unrated items, never
  sampled metrics (Krichene and Rendle 2020).
- Jester: split by user, features from training users only; the dense block is the test bed for H3.
- Metrics: RMSE and MAE (sanity), NDCG@10 and Recall@10 on held-out items, bad-hit rate@10,
  weighted ECE and Brier on `P(r <= 2)`, catalogue coverage, genre entropy using all genre flags.
- Baselines (strong ones, per Dacrema et al. 2019): popularity, item mean, user + item biases,
  biased MF (Koren et al. 2009), item kNN, ordinal logistic regression.
- Statistics: per-user paired tests, fold-level replication, effect sizes with CIs, seeds fixed and
  logged, one command reproduces every table.

## Steps

1. [done] Repo scaffold: package layout, pyproject, CI, pinned environment, data download script with
   checksums (MovieLens terms say the data may not be redistributed, so the data stays out of the
   repo), the original notebook archived unchanged under `legacy/` with a short errata note.
2. Data layer: loaders for the official folds and Jester, fold-safe feature builder, tests that
   prove no test rating reaches a training feature.
3. Metrics: NDCG, recall, bad-hit rate, ECE, Brier, exact discrete CVaR, each tested against
   hand-computed cases and properties.
4. Baselines with fold-level results and CIs.
5. Ordinal SVM (threshold decomposition, linear on sparse features, kernel approximation as an
   option), cross-fitted calibration, monotonicity fix.
6. Synthetic oracle generator, exact CVaR and regret, tests.
7. Risk-aware rankers and risk-return curves on validation folds only.
8. Preregistration frozen (hypotheses, margins, cut-offs, analysis code hash).
9. Conformal risk control on the Jester dense block; missing-not-at-random analysis on MovieLens.
10. Main runs on the test folds, statistics, honest write-up including what failed.
11. Errata: re-run the original notebook's pipeline with bugs A1-A3 fixed, to show what changes.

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
Koren, Bell, Volinsky. Matrix Factorization Techniques for Recommender Systems. Computer 2009.
Krichene, Rendle. On Sampled Metrics for Item Recommendation. KDD 2020.
Nadeau, Bengio. Inference for the Generalization Error. Machine Learning 2003.
Niculescu-Mizil, Caruana. Predicting Good Probabilities with Supervised Learning. ICML 2005.
Platt. Probabilistic Outputs for Support Vector Machines. 1999.
Rockafellar, Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2000.
Schnabel, Swaminathan, Singh, Chandak, Joachims. Recommendations as Treatments. ICML 2016.
Wang, Zhu. Portfolio Theory of Information Retrieval. SIGIR 2009.

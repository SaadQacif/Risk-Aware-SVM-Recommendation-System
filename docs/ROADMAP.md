# Roadmap

This is the research plan for the repository, written before the work began. Its hypotheses were
a draft; they were frozen, with margins and decision rules, in `PREREGISTRATION.md` (step 8)
before any test fold was used, and anything that changed after that is reported as a deviation.
All eleven steps are done. Results and discussion are in `docs/REPORT.md`.

## Research question

When an ordinal SVM is turned into a full predictive distribution over a user's rating, are its
lower-tail estimates calibrated well enough that ranking by CVaR, rather than by the mean, lowers
the share of disliked items in a top-10 list at a small, measured cost in ranking accuracy? And
can conformal risk control turn that share into a finite-sample guarantee where the data allow it?

A dislike is a rating $`r \le 2`$ on MovieLens (17.5% of all ratings). On Jester it is a low cut on
the $`[-10, 10]`$ scale, fixed in the preregistration before any test data were touched.

## Method in one paragraph

Ratings are ordinal, from 1 to 5. Following Frank and Hall (2001), we fit one SVM per threshold
$`t`$ for $`\Pr(r \gt t \mid u, i)`$, on sparse one-hot user and item indicators plus side features
computed from training folds only. Each is calibrated by cross-fitting (Platt, or isotonic
regression following Niculescu-Mizil and Caruana 2005), monotonicity across thresholds is
enforced, and a probability is read off for each rating level. From that distribution we compute
the mean, $`\Pr(r \le 2)`$ and $`\mathrm{CVaR}_\alpha`$, the mean of the worst $`\alpha`$-fraction of
the rating distribution (Rockafellar and Uryasev 2000), which has an exact closed form for a
discrete distribution. The rankers are the mean, $`\mathbb{E}[r] - \lambda \, \mathrm{sd}(r)`$ (the
portfolio view of ranking, Wang and Zhu 2009), the mean with a $`\Pr(r \le 2)`$ penalty, and
$`\mathrm{CVaR}_\alpha`$. Chu and Keerthi's support vector ordinal regression is the second SVM
variant.

## Hypotheses (draft, frozen later in the preregistration)

**H1, calibration.** On held-out ratings, the cross-fitted ordinal SVM's $`\Pr(r \le 2)`$ has
weighted ECE and Brier score no worse than ordinal logistic regression and a biased
matrix-factorisation model with a fitted noise model, with a non-inferiority margin fixed in
advance.

**H2, risk-return.** CVaR ranking lowers the bad-hit rate in the top 10 relative to mean ranking,
while NDCG@10 drops by at most a preset margin. Tests are paired by user, with a Wilcoxon
signed-rank test and bootstrap confidence intervals, replicated on each of the five official
ML-100k folds, with Holm's correction.

**H3, guarantee.** On the Jester block of 10 jokes rated by 99.9% of users, which is close to
missing at random, conformal risk control (Angelopoulos et al. 2024) keeps the realised bad rate
at or below the target $`\varepsilon`$. On MovieLens, where ratings are missing not at random, we
expect violations and will report them. That is a planned negative result, not a failure to hide.

## Ground truth we can check exactly

A synthetic generator with latent user and item factors, fitted to ML-100k, gives the true rating
distribution for every pair. That lets us compute exact CVaR, the oracle top 10 under each ranker
and the regret of each learned model, and it lets tests check the CVaR code with rational
arithmetic.

## Evaluation protocol

There are two ranking protocols, because a bad recommendation can only be counted where a rating
exists.

**P1, rated items.** For each test user, rank only the items they rated in the test split. The
bad-hit rate at 10 (the share of the top 10 with a disliked rating), NDCG@10 with graded gains
and calibration are exact here. On MovieLens this conditions on what users chose to rate, so it
is biased in a direction these data cannot measure; on the Jester dense block almost every rating
exists, so the bias is negligible there.

**P2, full catalogue.** Rank every item the user has not rated in the training split, and score
recall@10 and NDCG@10 against held-out ratings $`r \ge 4`$, with catalogue coverage. Sampled metrics
are never used (Krichene and Rendle 2020). P2 cannot measure the bad-hit rate and is reported for
comparability. Genre entropy was also planned for P2; it was not reported.

**Splits.** On MovieLens the official u1 to u5 folds serve all tests. Everything that is fitted
(features, scalers, SVMs, calibrators) sees `uX.base` only, and hyperparameters, the CVaR level and
risk weights are chosen by inner validation inside `uX.base`, never on `uX.test`. The plan also named the ua and ub splits (10 held-out ratings per user) as a
per-user check; that check was not run. On Jester, users
are split 80/20 with a fixed seed and joke statistics come from training users only. For a test
user, ratings outside the dense block are the observed history; the dense-block ratings are the
targets and never reach any feature.

**Ties.** Every ranking metric is the exact expectation over a uniformly random order of tied items
(McSherry and Najork 2008), so a model that scores everything the same gets the random-ranking
value rather than whatever order the data happened to be stored in. For small $`\alpha`$ many items
share $`\mathrm{CVaR}_\alpha = 1`$, so $`\alpha`$ is chosen from a preset grid on validation data and
CVaR ties are broken by the mean.

**Metrics, baselines and statistics.** RMSE and MAE serve as sanity checks next to the P1 and P2
metrics, weighted ECE and the Brier score of $`\Pr(r \le 2)`$. The baselines are the strong ones
that Dacrema et al. (2019) ask for: popularity, item mean, user and item biases, biased MF (Koren
et al. 2009), item kNN and ordinal logistic regression. Statistics are per-user paired tests with
fold-level replication and effect sizes with confidence intervals, seeds are fixed, and one
command reproduces each table.

## Steps

| step | work | status |
|---|---|---|
| 1 | Package layout, CI, pinned environment, checksummed data download (MovieLens may not be redistributed, so data stay out of the repository), original notebook archived with an errata | done |
| 2 | Loaders for the official folds and Jester, fold-safe feature builder, tests that no test rating reaches a training feature | done |
| 3 | NDCG, recall, bad-hit rate, ECE, Brier and exact discrete CVaR, tested against hand-computed cases and properties | done |
| 4 | Baselines with fold-level results and confidence intervals | done |
| 5 | Threshold SVM on sparse features with cross-fitted calibration and the monotonicity fix, SVOR as the second variant. A kernel approximation was not added: the linear models fit in seconds and validation gave no sign it was needed | done |
| 6 | Synthetic generator (one noise scale, or one per item) with exact distributions and tests; a cumulative logit rather than the probit first planned | done |
| 7 | Risk-aware rankers and risk-return curves on validation folds only (`results/development.md`) | done |
| 8 | Preregistration frozen (`PREREGISTRATION.md`) | done |
| 9 | Conformal risk control on the Jester dense block (`results/jester_test.md`) and the missing-not-at-random analysis in the synthetic world (`results/crc_synthetic.md`) | done |
| 10 | Main runs on the test folds, statistics and the write-up, including what failed (`results/main.md`, `docs/REPORT.md`) | done |
| 11 | The original notebook's recommender re-run with its bugs fixed (`results/legacy_rerun.md`) | done |

A possible extension is the Coat dataset (Schnabel et al. 2016), which has ratings on randomly
assigned items and so gives an unbiased check of H2 and H3.

## References

Angelopoulos, Bates, Fisch, Lei, Schuster. Conformal Risk Control. ICLR 2024.

Bengio, Grandvalet. No Unbiased Estimator of the Variance of K-Fold Cross-Validation. JMLR 2004.

Chu, Keerthi. Support Vector Ordinal Regression. Neural Computation 2007.

Dacrema, Cremonesi, Jannach. Are We Really Making Much Progress? RecSys 2019.

Dietterich. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 1998.

Frank, Hall. A Simple Approach to Ordinal Classification. ECML 2001.

Goldberg, Roeder, Gupta, Perkins. Eigentaste. Information Retrieval 2001.

Harper, Konstan. The MovieLens Datasets. ACM TiiS 2015.

Koren, Bell, Volinsky. Matrix Factorization Techniques for Recommender Systems. Computer 2009.

Koren. Factor in the Neighbors: Scalable and Accurate Collaborative Filtering. ACM TKDD 2010.

Krichene, Rendle. On Sampled Metrics for Item Recommendation. KDD 2020.

Kumar, Liang, Ma. Verified Uncertainty Calibration. NeurIPS 2019.

McCullagh. Regression Models for Ordinal Data. JRSS B 1980.

McSherry, Najork. Computing Information Retrieval Performance Measures Efficiently in the Presence of Tied Scores. ECIR 2008.

Nadeau, Bengio. Inference for the Generalization Error. Machine Learning 2003.

Niculescu-Mizil, Caruana. Predicting Good Probabilities with Supervised Learning. ICML 2005.

Platt. Probabilistic Outputs for Support Vector Machines. 1999.

Rockafellar, Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2000.

Schnabel, Swaminathan, Singh, Chandak, Joachims. Recommendations as Treatments. ICML 2016.

Wang, Zhu. Portfolio Theory of Information Retrieval. SIGIR 2009.

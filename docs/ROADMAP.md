# Roadmap

This is the research plan for the repository, written before the work began. Its hypotheses were
a draft; they were frozen, with margins and decision rules, in [`PREREGISTRATION.md`](../PREREGISTRATION.md) (step 8)
before any test fold was used, and anything that changed after that is reported as a deviation.
All eleven steps are done. Results and discussion are in [`docs/REPORT.md`](REPORT.md).

## Research question

When an ordinal SVM is turned into a full predictive distribution over a user's rating, are its
lower-tail estimates calibrated well enough that ranking by CVaR, rather than by the mean, lowers
the share of disliked items in a top-10 list at a small, measured cost in ranking accuracy? And
can conformal risk control turn that share into a finite-sample guarantee where the data allow it?

A dislike is a rating $`r \le 2`$ on MovieLens (17.5% of all ratings). On Jester it is a low cut on
the $`[-10, 10]`$ scale, fixed in the preregistration before any test data were touched.

## Method in one paragraph

Ratings are ordinal, from 1 to 5. Following [Frank and Hall (2001)](https://doi.org/10.1007/3-540-44795-4_13), we fit one SVM per threshold
$`t`$ for $`\Pr(r \gt t \mid u, i)`$, on sparse one-hot user and item indicators plus side features
computed from training folds only. Each is calibrated by cross-fitting ([Platt](https://ei.is.mpg.de/publications/974), or isotonic
regression following [Niculescu-Mizil and Caruana 2005](https://doi.org/10.1145/1102351.1102430)), monotonicity across thresholds is
enforced, and a probability is read off for each rating level. From that distribution we compute
the mean, $`\Pr(r \le 2)`$ and $`\mathrm{CVaR}_\alpha`$, the mean of the worst $`\alpha`$-fraction of
the rating distribution ([Rockafellar and Uryasev 2000](https://doi.org/10.21314/JOR.2000.038)), which has an exact closed form for a
discrete distribution. The rankers are the mean, $`\mathbb{E}[r] - \lambda \, \mathrm{sd}(r)`$ (the
portfolio view of ranking, [Wang and Zhu 2009](https://doi.org/10.1145/1571941.1571963)), the mean with a $`\Pr(r \le 2)`$ penalty, and
$`\mathrm{CVaR}_\alpha`$. [Chu and Keerthi's](https://doi.org/10.1162/neco.2007.19.3.792) support vector ordinal regression is the second SVM
variant.

## Hypotheses (draft, frozen later in the preregistration)

**H1, calibration.** On held-out ratings, the cross-fitted ordinal SVM's $`\Pr(r \le 2)`$ has
weighted ECE and Brier score no worse than ordinal logistic regression and a biased
matrix-factorisation model with a fitted noise model, with a non-inferiority margin fixed in
advance.

**H2, risk-return.** CVaR ranking lowers the bad-hit rate in the top 10 relative to mean ranking,
while NDCG@10 drops by at most a preset margin. Tests are paired by user, with a [Wilcoxon](https://doi.org/10.2307/3001968)
signed-rank test and bootstrap confidence intervals, replicated on each of the five official
ML-100k folds, with [Holm's](https://www.jstor.org/stable/4615733) correction.

**H3, guarantee.** On the Jester block of 10 jokes rated by 99.9% of users, which is close to
missing at random, conformal risk control ([Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)) keeps the realised bad rate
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
are never used ([Krichene and Rendle 2020](https://doi.org/10.1145/3394486.3403226)). P2 cannot measure the bad-hit rate and is reported for
comparability. Genre entropy was also planned for P2; it was not reported.

**Splits.** On MovieLens the official u1 to u5 folds serve all tests. Everything that is fitted
(features, scalers, SVMs, calibrators) sees `uX.base` only, and hyperparameters, the CVaR level and
risk weights are chosen by inner validation inside `uX.base`, never on `uX.test`. The plan also named the ua and ub splits (10 held-out ratings per user) as a
per-user check; that check was not run. On Jester, users
are split 80/20 with a fixed seed and joke statistics come from training users only. For a test
user, ratings outside the dense block are the observed history; the dense-block ratings are the
targets and never reach any feature.

**Ties.** Every ranking metric is the exact expectation over a uniformly random order of tied items
([McSherry and Najork 2008](https://doi.org/10.1007/978-3-540-78646-7_38)), so a model that scores everything the same gets the random-ranking
value rather than whatever order the data happened to be stored in. For small $`\alpha`$ many items
share $`\mathrm{CVaR}_\alpha = 1`$, so $`\alpha`$ is chosen from a preset grid on validation data and
CVaR ties are broken by the mean.

**Metrics, baselines and statistics.** RMSE and MAE serve as sanity checks next to the P1 and P2
metrics, weighted ECE and the Brier score of $`\Pr(r \le 2)`$. The baselines are the strong ones
that [Ferrari Dacrema et al. (2019)](https://doi.org/10.1145/3298689.3347058) ask for: popularity, item mean, user and item biases, biased MF ([Koren
et al. 2009](https://doi.org/10.1109/MC.2009.263)), item kNN and ordinal logistic regression. Statistics are per-user paired tests with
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
| 7 | Risk-aware rankers and risk-return curves on validation folds only ([`results/development.md`](../results/development.md)) | done |
| 8 | Preregistration frozen ([`PREREGISTRATION.md`](../PREREGISTRATION.md)) | done |
| 9 | Conformal risk control on the Jester dense block ([`results/jester_test.md`](../results/jester_test.md)) and the missing-not-at-random analysis in the synthetic world ([`results/crc_synthetic.md`](../results/crc_synthetic.md)) | done |
| 10 | Main runs on the test folds, statistics and the write-up, including what failed ([`results/main.md`](../results/main.md), [`docs/REPORT.md`](REPORT.md)) | done |
| 11 | The original notebook's recommender re-run with its bugs fixed ([`results/legacy_rerun.md`](../results/legacy_rerun.md)) | done |
| 12 | Conformal risk control from chosen to random exposure on Coat, preregistered separately ([`docs/PREREGISTRATION_COAT.md`](PREREGISTRATION_COAT.md), [`results/coat.md`](../results/coat.md)) | done |
| 13 | The tailsvm library in Python, Rust and Julia ([`tailsvm/`](../tailsvm/)) | done |

## References

### Risk measures and risk-aware ranking

Rockafellar, R. T. and Uryasev, S. (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *Journal of Risk* 2(3), 21-41.

Wang, J. and Zhu, J. (2009). [Portfolio theory of information retrieval](https://doi.org/10.1145/1571941.1571963). *SIGIR 2009*.

### Ordinal models, support vector machines and calibration

Chu, W. and Keerthi, S. S. (2007). [Support vector ordinal regression](https://doi.org/10.1162/neco.2007.19.3.792). *Neural Computation* 19(3), 792-815.

Frank, E. and Hall, M. (2001). [A simple approach to ordinal classification](https://doi.org/10.1007/3-540-44795-4_13). *ECML 2001*, 145-156.

McCullagh, P. (1980). [Regression models for ordinal data](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x). *Journal of the Royal Statistical Society, Series B* 42(2), 109-127.

Platt, J. C. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In Smola, Bartlett, Schölkopf and Schuurmans (eds.), [*Advances in Large Margin Classifiers*](https://ei.is.mpg.de/publications/974), MIT Press.

Niculescu-Mizil, A. and Caruana, R. (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *ICML 2005*.

Kumar, A., Liang, P. and Ma, T. (2019). [Verified uncertainty calibration](https://papers.nips.cc/paper/8635-verified-uncertainty-calibration). *NeurIPS 2019*. Preprint [arXiv:1909.10155](https://arxiv.org/abs/1909.10155).

### Recommendation baselines and evaluation

Koren, Y., Bell, R. and Volinsky, C. (2009). [Matrix factorization techniques for recommender systems](https://doi.org/10.1109/MC.2009.263). *Computer* 42(8), 30-37.

Koren, Y. (2010). [Factor in the neighbors: scalable and accurate collaborative filtering](https://doi.org/10.1145/1644873.1644874). *ACM Transactions on Knowledge Discovery from Data* 4(1), 1-24.

Ferrari Dacrema, M., Cremonesi, P. and Jannach, D. (2019). [Are we really making much progress? A worrying analysis of recent neural recommendation approaches](https://doi.org/10.1145/3298689.3347058). *RecSys 2019*.

Krichene, W. and Rendle, S. (2020). [On sampled metrics for item recommendation](https://doi.org/10.1145/3394486.3403226). *KDD 2020*.

McSherry, F. and Najork, M. (2008). [Computing information retrieval performance measures efficiently in the presence of tied scores](https://doi.org/10.1007/978-3-540-78646-7_38). *ECIR 2008*, 414-421.

### Conformal risk control and missing data

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). *ICLR 2024*. Preprint [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).

Schnabel, T., Swaminathan, A., Singh, A., Chandak, N. and Joachims, T. (2016). [Recommendations as treatments: debiasing learning and evaluation](https://proceedings.mlr.press/v48/schnabel16.html). *ICML 2016*, PMLR 48. Preprint [arXiv:1602.05352](https://arxiv.org/abs/1602.05352).

### Statistical comparison of learning algorithms

Bengio, Y. and Grandvalet, Y. (2004). [No unbiased estimator of the variance of K-fold cross-validation](https://www.jmlr.org/papers/v5/grandvalet04a.html). *Journal of Machine Learning Research* 5, 1089-1105.

Dietterich, T. G. (1998). [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197). *Neural Computation* 10(7), 1895-1923.

Nadeau, C. and Bengio, Y. (2003). [Inference for the generalization error](https://doi.org/10.1023/A:1024068626366). *Machine Learning* 52(3), 239-281.

### Datasets

Harper, F. M. and Konstan, J. A. (2015). [The MovieLens datasets: history and context](https://doi.org/10.1145/2827872). *ACM Transactions on Interactive Intelligent Systems* 5(4), 1-19.

Goldberg, K., Roeder, T., Gupta, D. and Perkins, C. (2001). [Eigentaste: a constant time collaborative filtering algorithm](https://doi.org/10.1023/A:1011419012209). *Information Retrieval* 4(2), 133-151.

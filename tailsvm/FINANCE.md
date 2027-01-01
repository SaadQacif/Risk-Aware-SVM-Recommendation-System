# Mathematical applicability to quantitative finance

tailsvm is a general library for risk-sensitive statistical learning. Its mathematics overlaps with
quantitative finance in three places: the conditional value at risk that it computes and optimises,
the predictive distributions over ordered outcomes that its ordinal models return, and the
distribution-free calibration of conformal risk control. The library provides mathematical and
computational primitives relevant to risk-sensitive quantitative modelling. Its present empirical
validation concerns recommender systems ([`docs/REPORT.md`](../docs/REPORT.md)); financial
forecasting, portfolio-level risk estimation and trading-system performance remain outside the
evaluated scope. This page states the conditions under which its guarantees apply to financial
problems.

## Risk functionals and optimisation objectives

For a distribution $`P`$ on levels $`v_1 \lt \dots \lt v_K`$ and $`\alpha \in (0, 1]`$, the library
computes the lower-tail value

```math
\mathrm{CVaR}_\alpha(P) = \frac{1}{\alpha} \int_0^\alpha F_P^{-1}(u) \, du,
```

the mean of the worst $`\alpha`$ share of the outcomes when larger is better
([`docs/theory.md`](../docs/theory.md), Section 1). The CVaR-SVM minimises
$`\tfrac{1}{2} \lVert w \rVert^2 + C \, \mathrm{CVaR}^{+}_\alpha(\ell)`$, where $`\mathrm{CVaR}^{+}_\alpha`$
is the mean of the largest $`\alpha`$ share of the hinge losses $`\ell_i = \max(0, 1 - y_i (w^\top x_i + b))`$
of the training points (Section 10), and conformal risk control picks a threshold whose expected
loss on a new exchangeable user is at most a target $`\varepsilon`$ (Theorem 7).

## Conditions for applicability to financial systems

**CVaR of classification losses is not the Expected Shortfall of financial losses.** Expected
Shortfall of a portfolio loss $`L`$ at level $`\alpha`$ is the mean of the worst $`\alpha`$ tail of
the distribution of $`L`$ ([Acerbi and Tasche 2002](https://doi.org/10.1016/S0378-4266(02)00283-2)),
the measure on which the internal models approach of the Basel market risk standard rests
([BCBS 2019](https://www.bis.org/bcbs/publ/d457.htm)). The same functional appears in the CVaR-SVM,
but applied to the empirical distribution of hinge losses of a classifier on its training set. Those
losses are surrogates for misclassification, measured in margin units, and the objective is a
training criterion. Minimising it does not bound the tail of a profit and loss distribution, and a
classifier with a small tail of hinge losses can still produce large financial losses if its errors
fall on the largest positions. The two settings share the optimisation identity of
[Rockafellar and Uryasev (2000)](https://doi.org/10.21314/JOR.2000.038) and no further guarantee.

**Marginal predictive distributions are not joint portfolio-loss distributions.** The ordinal models
return, for each input, a distribution over $`K`$ ordered outcomes, and the rankers compare these
marginals one by one. A portfolio's risk depends on the joint distribution of its components:
Expected Shortfall is subadditive over the joint law
([Artzner, Delbaen, Eber and Heath 1999](https://doi.org/10.1111/1467-9965.00068)), and the CVaR of
a sum is not a function of the marginal CVaRs. Ranking assets by the CVaR of their marginal return
buckets would ignore dependence, on which the tail of a portfolio's loss distribution depends. A
discretisation of returns into $`K`$ levels also loses the size of moves inside a bucket, and the
bound of Theorem 2 controls the CVaR error only through the Wasserstein distance between the
predicted and true distributions on the same levels, not the error caused by the buckets themselves.

**Exchangeable calibration users are not dependent financial time series.** Theorem 7 holds when the
calibration users and the new user are exchangeable, and the guarantee is on average over the draw
of all of them. Returns, volatilities and order flow are serially dependent and non-stationary, so a
threshold calibrated on past days is not covered by the theorem when it is applied to the next day.
Methods for that setting exist, for instance weighted conformal prediction with a coverage gap that
depends on the deviation from exchangeability
([Barber, Candès, Ramdas and Tibshirani 2023](https://doi.org/10.1214/23-AOS2276)), but tailsvm does
not implement them, and their behaviour lies outside the scope of its tests and studies.

**Kernel latency is not trading-system latency.** The figures in [`BENCHMARKS.md`](BENCHMARKS.md)
time numerical kernels on prepared arrays in memory on one machine: 50.3 ns for the CVaR of one
distribution in Rust, 36.7 ms for a million on one thread. A trading system's latency is dominated
by market data handling, networking, risk checks and order routing, none of which is measured here,
and the measurements carry the run-to-run variation of a shared virtual machine, so they do not
establish a latency budget. The Rust crate allocates nothing in its batch kernel, a computational
property relevant to latency-sensitive workloads; its behaviour inside such a system has not been
evaluated.

## Prospective quantitative-finance applications

Under these conditions, the components could be studied on financial problems with an ordinal
outcome whose lower tail is of interest, for example credit rating transitions, or returns grouped
into a small number of ordered classes. The exact certificate of Proposition 21 holds for every
accepted input, whatever its distribution, and the exact conformal decision of Proposition 20 adds
no rounding error to the guarantee of Theorem 7, which still requires exchangeability. Any such
study would need its own preregistered design, data, baselines and evaluation under serial
dependence. These applications remain outside the scope of the current empirical evaluation.

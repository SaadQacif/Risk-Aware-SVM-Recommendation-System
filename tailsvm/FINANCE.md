# Relevance to quantitative finance, and its limits

tailsvm is a general library for risk-sensitive statistical learning. Its mathematics overlaps
with quantitative finance in three places: the conditional value at risk that it computes and
optimises, the predictive distributions over ordered outcomes that its ordinal models return,
and the distribution-free calibration of conformal risk control. This page says what carries
over and what does not. Nothing here is evidence that the library makes money, finds alpha or is
ready for production trading, and no such claim is made: the only empirical evidence in this
repository is about recommender systems ([`docs/REPORT.md`](../docs/REPORT.md)).

## What the library computes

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

## Four distinctions

**CVaR of classification losses is not the Expected Shortfall of financial losses.** Expected
Shortfall of a portfolio loss $`L`$ at level $`\alpha`$ is the mean of the worst $`\alpha`$ tail of
the distribution of $`L`$ ([Acerbi and Tasche 2002](https://doi.org/10.1016/S0378-4266(02)00283-2)),
the measure on which the internal models approach of the Basel market risk standard rests
([BCBS 2019](https://www.bis.org/bcbs/publ/d457.htm)). The same functional appears in the CVaR-SVM,
but applied to the empirical distribution of hinge losses of a classifier on its training set.
Those losses are surrogates for misclassification, measured in margin units, and the objective
is a training criterion. Minimising it says nothing about the tail of any profit and loss, and a
classifier with a small tail of hinge losses can still produce large financial losses if its
errors fall on the positions that matter. The optimisation identity behind both is the one of
[Rockafellar and Uryasev (2000)](https://doi.org/10.21314/JOR.2000.038); that is where the overlap
ends.

**Marginal predictive distributions are not joint portfolio-loss distributions.** The ordinal
models return, for each input, a distribution over $`K`$ ordered outcomes, and the rankers
compare these marginals one by one. A portfolio's risk depends on the joint distribution of its
components: Expected Shortfall is subadditive over the joint law
([Artzner, Delbaen, Eber and Heath 1999](https://doi.org/10.1111/1467-9965.00068)), and the CVaR of a sum
is not a function of the marginal CVaRs. Ranking assets by the CVaR of their marginal return
buckets would ignore dependence, which is where tail risk concentrates in a crisis. A
discretisation of returns into $`K`$ levels also loses the size of moves inside a bucket, and the
bound of Theorem 2 controls the CVaR error only through the Wasserstein distance between the
predicted and true distributions on the same levels, not the error caused by the buckets
themselves.

**Exchangeable calibration users are not dependent financial time series.** Theorem 7 holds when
the calibration users and the new user are exchangeable, and the guarantee is on average over
the draw of all of them. Returns, volatilities and order flow are serially dependent and
non-stationary, so a threshold calibrated on past days is not covered by the theorem when it is
applied to the next day. Methods for that setting exist, for instance weighted conformal
prediction with a coverage gap that depends on the deviation from exchangeability
([Barber, Candès, Ramdas and Tibshirani 2023](https://doi.org/10.1214/23-AOS2276)), but tailsvm does not
implement them, and its tests and studies say nothing about how they would behave.

**Kernel latency is not trading-system latency.** The figures in [`BENCHMARKS.md`](BENCHMARKS.md)
time numerical kernels on prepared arrays in memory on one machine: 17 ns for the CVaR of one
distribution in Rust, 22 ms for a million on one thread. A trading system's latency is dominated
by market data handling, networking, risk checks and order routing, none of which is measured
here, and the measurements carry run-to-run variation on a shared virtual machine that a latency
budget could not accept. The Rust crate allocates nothing in its batch kernel, which is a
property worth having in a latency-sensitive system, but it has not been tested in one.

## Where the methods could be studied

With those limits stated, a researcher could study the components on financial problems with an
ordinal outcome and a reason to care about its lower tail, for example rating transitions, or
returns grouped into a small number of ordered classes. The exact certificate of
Proposition 21 and the exact conformal decision of Proposition 20 give guarantees that do not
depend on the data, which can make them useful as checked building blocks. Any such study would
need its own preregistered design, data, baselines and evaluation under serial dependence, and
none of it has been done in this repository.

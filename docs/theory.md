# Theory

This document states and proves the results on which the experiments and the library rely, and names
the code that implements them. Theorems 1 and 2, Corollary 3 and Propositions 4, 8 and 9 are checked
numerically in [`tests/test_theory.py`](../tests/test_theory.py) and Proposition 6 in
[`tests/test_svm.py`](../tests/test_svm.py); the tests of the results used by the library are listed
in [`tailsvm/TRACEABILITY.md`](../tailsvm/TRACEABILITY.md).

**Notation.** A rating $`X`$ takes values in levels $`v_1 \lt v_2 \lt \dots \lt v_K`$ with
probabilities $`p_1, \dots, p_K`$ and distribution function $`F(x) = \Pr(X \le x)`$. Write
$`F_j = F(v_j)`$, $`F_0 = 0`$, and $`F^{-1}(t) = \min \lbrace v_j : F_j \ge t \rbrace`$ for
$`t \in (0, 1]`$. Higher ratings are better, so risk sits in the lower tail. Throughout,
$`\alpha \in (0, 1]`$ and $`(y)^{+} = \max(y, 0)`$.

## 1. Lower-tail CVaR of a discrete rating distribution

**Definition.** The lower-tail conditional value at risk at level $`\alpha`$ is the mean of the
worst $`\alpha`$-fraction of probability mass,

```math
\mathrm{CVaR}_\alpha(X) = \frac{1}{\alpha} \int_0^\alpha F^{-1}(t) \, dt .
```

**Theorem 1 (three closed forms).** For every $`\alpha \in (0, 1]`$,

```math
\begin{aligned}
\mathrm{CVaR}_\alpha(X)
&= \frac{1}{\alpha} \sum_{j=1}^{K} v_j \min\bigl(p_j, (\alpha - F_{j-1})^{+}\bigr) && \text{(A)} \\
&= v_K - \frac{1}{\alpha} \int_{v_1}^{v_K} \min\bigl(F(x), \alpha\bigr) \, dx && \text{(B)} \\
&= \max_{c \in \mathbb{R}} \Bigl\lbrace c - \frac{1}{\alpha} \, \mathbb{E}\bigl[(c - X)^{+}\bigr] \Bigr\rbrace , \text{ attained at } c^{\star} = F^{-1}(\alpha) . && \text{(C)}
\end{aligned}
```

Form (A) is the one computed in the study's code (`rasvm.risk.lower_cvar`) and in
`tailsvm.lower_cvar_exact`, in rational arithmetic. The library computes (B) in floating point,
written as $`v_K - \sum_{j \lt K} (v_{j+1} - v_j) \min(F_j / \alpha, 1)`$, because all its terms are
non-negative (Section 11), and it computes (C) as an independent check. (B) gives the Lipschitz
bound of Section 2 and (C) is the variational form of [Rockafellar and Uryasev (2000)](https://doi.org/10.21314/JOR.2000.038).

*Proof.* (A). The quantile function equals $`v_j`$ on $`(F_{j-1}, F_j]`$, and this interval meets
$`(0, \alpha]`$ in a set of length $`(\min(F_j, \alpha) - F_{j-1})^{+} = \min(p_j, (\alpha - F_{j-1})^{+})`$.

(B). Since $`F`$ is a right-continuous step function, $`F(x) \ge t`$ if and only if
$`x \ge F^{-1}(t)`$, so $`F^{-1}(t) = v_1 + \int_{v_1}^{v_K} \mathbf{1}\lbrace F(x) \lt t \rbrace \, dx`$.
Integrating over $`t \in (0, \alpha]`$ and exchanging the integrals (Tonelli),

```math
\int_0^\alpha F^{-1}(t) \, dt
= \alpha v_1 + \int_{v_1}^{v_K} \bigl(\alpha - \min(F(x), \alpha)\bigr) \, dx
= \alpha v_K - \int_{v_1}^{v_K} \min\bigl(F(x), \alpha\bigr) \, dx .
```

(C). Since $`\mathbb{E}[(c - X)^{+}] = \int_{-\infty}^{c} F(x) \, dx`$, the objective is
$`g(c) = c - \frac{1}{\alpha} \int_{-\infty}^{c} F(x) \, dx`$, a continuous piecewise linear
function with slope $`1 - F(x)/\alpha`$. The slope is positive where $`F \lt \alpha`$, that is for
$`x \lt c^{\star}`$, and non-positive from $`c^{\star}`$ on, so $`g`$ is maximised at $`c^{\star}`$.
Splitting the integral in (B) at $`c^{\star}`$, where $`\min(F, \alpha)`$ switches from $`F`$ to
$`\alpha`$, gives exactly $`g(c^{\star})`$. $`\blacksquare`$

So $`\mathrm{CVaR}_1 = \mathbb{E}[X]`$, $`\mathrm{CVaR}_\alpha`$ is non-decreasing in $`\alpha`$ and
tends to the smallest level with positive probability as $`\alpha \to 0`$. It is
translation-equivariant and positively homogeneous, and by (C) it is a maximum of functions
affine in the distribution, hence convex under mixtures.

Ratings are ordinal, and CVaR averages the levels $`v_j`$ as numbers, which treats the step from 1
to 2 as worth the step from 4 to 5. Every result here holds for any strictly increasing utility
$`u`$ in place of the levels, since the formulas take the levels as given: replace $`v_j`$ by
$`u(v_j)`$ and the statements are about the utility of the rating. The study uses $`u(v) = v`$.

## 2. Sensitivity of CVaR to distributional estimation error

Let $`P`$ and $`Q`$ be distributions on $`[v_1, v_K]`$ with distribution functions $`F_P`$ and
$`F_Q`$, and

```math
W_1(P, Q) = \int \lvert F_P - F_Q \rvert \, dx = \sum_{j=1}^{K-1} (v_{j+1} - v_j) \, \lvert F_P(v_j) - F_Q(v_j) \rvert
```

their Wasserstein-1 distance (code: `rasvm.risk.wasserstein1`).

**Theorem 2 (CVaR is $`1/\alpha`$-Lipschitz in $`W_1`$).** For all such $`P`$ and $`Q`$,

```math
\bigl\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \bigr\rvert \le \frac{W_1(P, Q)}{\alpha},
```

and the constant $`1/\alpha`$ cannot be improved.

*Proof.* Subtract the two copies of (B) and use that $`y \mapsto \min(y, \alpha)`$ is
1-Lipschitz. For tightness, let $`P`$ put mass $`\alpha`$ at $`x`$ and $`Q`$ put mass $`\alpha`$ at
$`x + d \lt v_K`$, both with the rest at $`v_K`$. Then the CVaRs are $`x`$ and $`x + d`$, and
$`W_1(P, Q) = \alpha d`$. $`\blacksquare`$

Since $`W_1 \le (v_K - v_1) \sup_x \lvert F_P(x) - F_Q(x) \rvert`$, a predicted distribution
function that is off by at most $`e`$ everywhere gives a CVaR error of at most
$`(v_K - v_1) e / \alpha`$, which is $`4e/\alpha`$ on MovieLens.

**Corollary 3 (a sufficient condition for the CVaR order).** If every item's prediction satisfies
$`W_1(P_i, Q_i) \le e`$ and $`\mathrm{CVaR}_\alpha(P_i) - \mathrm{CVaR}_\alpha(P_j) \gt 2e/\alpha`$,
the predicted CVaRs order $`i`$ and $`j`$ correctly. For the mean ($`\alpha = 1`$) a gap of $`2e`$
suffices.

*Proof.* By Theorem 2 each predicted CVaR is within $`e/\alpha`$ of the true one. $`\blacksquare`$

For a given distribution error, the gap that guarantees the CVaR order is therefore $`1/\alpha`$
times the gap that guarantees the mean order. This is a sufficient condition: two items can be
ordered correctly with a smaller gap. A small $`\alpha`$ targets the bad tail more sharply but amplifies estimation
error, which is why $`\alpha`$ is chosen on validation data from a fixed grid.

**Proposition 4 (CVaR bounds the dislike probability).** For any threshold $`t`$, if
$`\mathrm{CVaR}_\alpha(X) \gt t`$ then $`\Pr(X \le t) \lt \alpha`$.

*Proof.* If $`\Pr(X \le t) \ge \alpha`$, then $`F^{-1}(s) \le t`$ for all $`s \in (0, \alpha]`$, and
the definition gives $`\mathrm{CVaR}_\alpha(X) \le t`$. $`\blacksquare`$

With Theorem 2: if $`W_1(P, Q) \le e`$ and $`\mathrm{CVaR}_\alpha(Q) \gt t + e/\alpha`$, then the
true dislike probability $`\Pr(X \le t)`$ is below $`\alpha`$. A top-$`k`$ list built from such
items has an expected share of dislikes below $`\alpha`$. The bound depends on $`e`$, which real
data do not identify; the synthetic study measures it where the true distributions are known.

## 3. Distributional estimation with threshold SVMs

The [Frank-Hall](https://doi.org/10.1007/3-540-44795-4_13) decomposition fits one binary classifier
per threshold for $`G_t(x) = \Pr(X \gt v_t \mid x)`$, $`t = 1, \dots, K-1`$. Two facts are relevant.

**Remark 5 (an SVM score is not a probability).** Each threshold classifier minimises a
regularised empirical risk for the squared hinge loss $`\phi(a) = \max(0, 1 - a)^2`$. Over all
measurable scores its population minimiser is $`2 G_t(x) - 1`$
([Bartlett, Jordan and McAuliffe 2006](https://doi.org/10.1198/016214505000000907), Example 3), so in the limit of a rich enough class the score would
determine the probability. The fitted score is not that minimiser. It is a linear function of the
features, it is shrunk towards zero by the penalty on $`\lVert w \rVert^2`$, and it is not confined
to $`[-1, 1]`$, so $`(1 + s(x))/2`$ is neither a probability nor a consistent estimate of
$`G_t(x)`$. A monotone map from score to probability has to be fitted separately. We fit Platt's
sigmoid ([Platt 2000](https://ei.is.mpg.de/publications/974)) on decision values of data the SVM did not see, by $`K`$-fold
cross-fitting within the training data, because in-sample decision values are systematically
too confident.

**Proposition 6 (rearrangement does not increase a summed convex error).** The true $`G_t`$ is
non-increasing in $`t`$, but independently fitted estimates $`\hat G_t`$ can cross. Let
$`\hat G^{\star}`$ be $`\hat G`$ sorted in non-increasing order. For every convex $`\varphi`$,

```math
\sum_{t=1}^{K-1} \varphi\bigl(\hat G^{\star}_t - G_t\bigr) \le \sum_{t=1}^{K-1} \varphi\bigl(\hat G_t - G_t\bigr),
```

so in particular the squared and absolute errors summed over thresholds do not increase
([Chernozhukov, Fernández-Val and Galichon 2009](https://doi.org/10.1093/biomet/asp030) prove the
continuous version). The statement concerns such sums only: it does not extend to each threshold
separately, or to the log loss of the distribution built from $`\hat G^{\star}`$, which are measured
and not guaranteed. Code: `rasvm.models.svm.rearrange`.

*Proof.* Suppose $`s \lt t`$ with $`\hat G_s \lt \hat G_t`$ (an inversion), while $`G_s \ge G_t`$. Put
$`A = \hat G_s - G_s`$, $`B = \hat G_t - G_t`$, $`A' = \hat G_t - G_s`$ and $`B' = \hat G_s - G_t`$. Then
$`A + B = A' + B'`$, and both $`A'`$ and $`B'`$ lie in $`[\min(A, B), \max(A, B)]`$ because
$`\hat G_s \lt \hat G_t`$ and $`G_t \le G_s`$. For convex $`\varphi`$ this gives
$`\varphi(A') + \varphi(B') \le \varphi(A) + \varphi(B)`$. Swapping $`\hat G_s`$ and $`\hat G_t`$
therefore does not increase the sum, and sorting is a finite sequence of such swaps. $`\blacksquare`$

After rearrangement,

```math
p_1 = 1 - \hat G^{\star}_1, \qquad p_j = \hat G^{\star}_{j-1} - \hat G^{\star}_j \ (1 \lt j \lt K), \qquad p_K = \hat G^{\star}_{K-1}
```

is a valid distribution once $`\hat G^{\star}`$ is clipped to $`[0, 1]`$. Clipping is a projection
onto a convex set that contains $`G`$, so it does not increase $`\lvert \hat G - G \rvert`$ either.

The second SVM variant (SVOR, after [Chu and Keerthi 2007](https://doi.org/10.1162/neco.2007.19.3.792)) learns one score $`s(x) = w^{\top} x`$
shared by all thresholds. Its distribution comes from a cumulative-logit model in $`s`$ fitted by
cross-fitting, which is monotone by construction, so no rearrangement is needed. We use a squared
hinge on all thresholds, a smooth variant of their implicit-constraint formulation, so that
L-BFGS applies.

## 4. Finite-sample guarantees by conformal risk control

Let users be exchangeable: calibration users $`1, \dots, n`$ and a new user $`n+1`$ are a random
sample, in random order, from the same population. For user $`i`$ and a strictness level
$`\lambda \in [0, 1]`$, recommend from a fixed set of $`m`$ items those whose predicted dislike
probability is below $`1 - \lambda`$, and let $`L_i(\lambda)`$ be the number of recommended items the
user dislikes divided by $`m`$. Then $`L_i(\lambda) \in [0, 1]`$ is non-increasing and
right-continuous in $`\lambda`$, because the recommended sets shrink as $`\lambda`$ grows, and
$`L_i(1) = 0`$.

**Theorem 7 ([Angelopoulos, Bates, Fisch, Lei and Schuster 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), Theorem 1).** Let
$`\hat R_n(\lambda) = \frac{1}{n} \sum_{i=1}^{n} L_i(\lambda)`$ and

```math
\hat\lambda = \inf \Bigl\lbrace \lambda : \frac{n}{n+1} \hat R_n(\lambda) + \frac{1}{n+1} \le \varepsilon \Bigr\rbrace .
```

Then $`\mathbb{E}\bigl[L_{n+1}(\hat\lambda)\bigr] \le \varepsilon`$, the expectation taken over
calibration and test users together. Code: `rasvm.conformal.risk_control`, which searches a grid
that ends at $`\lambda = 1`$; the infimum over a grid is at least the infimum over $`[0, 1]`$, so the
guarantee is kept.

The guarantee rests on two conditions. Users must be exchangeable, which holds on Jester because
users are split at random; the 0.1% who did not rate all ten dense-block jokes are dropped before
the split. And the loss must be observed. On the Jester dense block every recommended joke has a
rating, but on MovieLens only the items a user chose to rate do, so the guarantee covers the
observed loss and not the dislike rate among unrated items, which is what a recommender faces
when ratings are missing not at random ([Marlin and Zemel 2009](https://doi.org/10.1145/1639714.1639717)). Section 6 makes this precise.

## 5. Structural conditions for distinct risk-aware rankings

**Proposition 8 (stochastic order in common-shape location families).** Suppose every item's
predictive distribution has the form

```math
F_i(v_j) = \Psi\left(\frac{\theta_j - m_i}{s}\right), \qquad j = 1, \dots, K-1,
```

with one strictly increasing $`\Psi`$, one set of thresholds $`\theta`$ and one scale $`s \gt 0`$
shared by all items. If $`m_i \gt m_k`$, then $`\mathbb{E}[X_i] \gt \mathbb{E}[X_k]`$, and
$`\mathrm{CVaR}_\alpha(X_i) \ge \mathrm{CVaR}_\alpha(X_k)`$ and
$`\Pr(X_i \le t) \le \Pr(X_k \le t)`$ for every $`\alpha`$ and $`t`$. Such a family is a latent
location family of one shape: the rating is a latent variable $`m_i + sZ`$, with $`\Psi`$ the
distribution function of $`Z`$, cut at thresholds shared by all items. Each of these rankings
therefore preserves the stochastic order of the family: none of them reverses two items that the
mean orders. Ties are possible, for the CVaR exactly when both items hold at least $`\alpha`$ of
their mass on the lowest level, where it equals $`v_1`$, and for $`\Pr(X \le t)`$ at a degenerate
threshold, $`t \lt v_1`$ or $`t \ge v_K`$, where it is the same for every item. The code ranks by
CVaR and breaks ties by the mean (lexicographic order), so in such a family CVaR ranking is exactly
mean ranking. This holds in exact arithmetic; in floating point, two CVaRs that are equal in exact
arithmetic are computed within twice the bound of Theorem 19 of each other and can then be ordered
either way. Code: `rasvm.rankers.score`, `rasvm.synthetic.fit_world`.

*Proof.* If $`m_i \gt m_k`$ then $`F_i(v_j) \lt F_k(v_j)`$ for every $`j \lt K`$, since $`\Psi`$ is
strictly increasing, so $`X_i`$ strictly dominates $`X_k`$ in first order. By form (B) of
Theorem 1,

```math
\mathrm{CVaR}_\alpha = v_K - \frac{1}{\alpha} \sum_{j=1}^{K-1} (v_{j+1} - v_j) \min(F_j, \alpha),
```

which is non-increasing in each $`F_j`$, and strictly decreasing at $`\alpha = 1`$, where it is the
mean. Hence $`\mathbb{E}[X_i] \gt \mathbb{E}[X_k]`$, $`\mathrm{CVaR}_\alpha(X_i) \ge \mathrm{CVaR}_\alpha(X_k)`$, and
$`\Pr(X_i \le t) \le \Pr(X_k \le t)`$ is the dominance itself. In the lexicographic order, $`X_i`$
comes first when its CVaR is larger and, when the CVaRs are equal, because its mean is.
$`\blacksquare`$

The condition is on the family of distributions, not on the number of scores. A single-index model,
whose distribution depends on the features through one score, can produce distributions whose shape
changes with that score, for instance when the scale $`s`$ depends on $`m_i`$; it is then outside
the proposition, and CVaR ranking can differ from mean ranking.

The ordinal logit (one index $`w^{\top} x`$), SVOR (one learned score) and the Gaussian MF model
(fixed $`\sigma`$, so $`F_j = \Phi((c_j - m)/\sigma)`$) all have this form. For them, risk-aware
ranking returns the mean ranking for every $`\alpha`$ and every penalty weight, so they cannot
generate rankings distinct from expectation-based ranking and provide no test of hypothesis H2. A
risk-aware ranking can differ from the mean ranking only if the shape of the predicted distributions
changes across items in a way that a shift cannot express. The Frank-Hall SVM fits a separate weight
vector per threshold, which is why it is the model of H2. By the same argument, a data-generating
model whose true distributions form a common-shape location family provides no structural basis for
a ranking distinct from expectation-based ranking, which is why the synthetic study also uses a
model with one scale per item.

## 6. Conditions for catalogue-level risk identification

**Setting.** Fix the training data $`D`$, and so the fitted model and every $`p_{ij}`$. Let user
$`i`$'s catalogue be $`C_i`$, the items absent from their training ratings, and let
$`H_i \subseteq C_i`$ be their held-out rated items, with $`m_i = \lvert H_i \rvert`$. Every item of
$`C_i`$ has a rating $`r_{ij}`$, observed or not. For a rule that recommends
$`\lbrace j : p_{ij} \lt 1 - \lambda \rbrace`$, put
$`a_{ij}(\lambda) = \mathbf{1}\lbrace p_{ij} \lt 1 - \lambda \rbrace \, \mathbf{1}\lbrace r_{ij} \le 2 \rbrace`$
and write the observed loss and the realised catalogue risk as

```math
L_i(\lambda) = \frac{1}{m_i} \sum_{j \in H_i} a_{ij}(\lambda),
\qquad
T_i(\lambda) = \frac{1}{\lvert C_i \rvert} \sum_{j \in C_i} a_{ij}(\lambda) .
```

Let $`\pi_{ij} = \Pr(j \in H_i \mid D, r_{i\cdot})`$, so that $`\sum_{j \in C_i} \pi_{ij} = m_i`$, and
let $`A_i(\lambda) = \lbrace j \in C_i : a_{ij}(\lambda) = 1 \rbrace`$ be the disliked items the rule
recommends.

**Proposition 9.** Parts (a) and (b) are statements about one user, conditional on $`D`$ and on
that user's ratings $`r_{i\cdot}`$; parts (c) and (d) are about the draw of users.

(a) If $`H_i`$ is a uniformly random $`m_i`$-subset of $`C_i`$, then
$`\mathbb{E}[L_i(\lambda) \mid D, r_{i\cdot}] = T_i(\lambda)`$ for every $`\lambda`$.

(b) In general, for every $`\lambda`$,

```math
\mathbb{E}[L_i(\lambda) \mid D, r_{i\cdot}] - T_i(\lambda) = \frac{\lvert A_i(\lambda) \rvert}{m_i} \Bigl( \frac{1}{\lvert A_i(\lambda) \rvert} \sum_{j \in A_i(\lambda)} \pi_{ij} - \frac{m_i}{\lvert C_i \rvert} \Bigr),
```

so the observed loss understates the catalogue risk exactly when the recommended disliked items
are held out less often, on average, than the user's average item. In particular, if
$`\pi_{ij} \le m_i / \lvert C_i \rvert`$ for every $`j`$ with $`r_{ij} \le 2`$, then
$`\mathbb{E}[L_i(\lambda) \mid D, r_{i\cdot}] \le T_i(\lambda)`$ for every $`\lambda`$.

(c) Suppose that, given $`D`$, the users' pairs $`(r_{i\cdot}, H_i)`$, $`i = 1, \dots, n+1`$, are
exchangeable, and that $`H_{n+1}`$ is independent of $`(r_{i\cdot}, H_i)_{i \le n}`$ given $`D`$ and
$`r_{n+1,\cdot}`$. Under (a) for user $`n+1`$, $`\mathbb{E}[T_{n+1}(\hat\lambda)] = \mathbb{E}[L_{n+1}(\hat\lambda)] \le \varepsilon`$.
Under the condition at the end of (b) for user $`n+1`$, $`\mathbb{E}[T_{n+1}(\hat\lambda)] \ge \mathbb{E}[L_{n+1}(\hat\lambda)]`$.

(d) Let $`\hat\lambda`$ be the infimum over $`[0, 1]`$ in Theorem 7, let
$`\bar R(\lambda) = \frac{1}{n+1} \sum_{i=1}^{n+1} L_i(\lambda)`$, and suppose the loss functions
$`L_1, \dots, L_{n+1}`$ are exchangeable and, almost surely, every jump of $`\bar R`$ is at most
$`1/(n+1)`$. Then

```math
\mathbb{E}\bigl[L_{n+1}(\hat\lambda)\bigr] \ge \mathbb{E}\Bigl[\min\Bigl\lbrace \bar R(0), \; \varepsilon - \frac{2}{n+1} \Bigr\rbrace\Bigr] .
```

Here $`\bar R(0)`$ is the mean loss evaluated at $`\lambda = 0`$. The rule then keeps the candidates
with $`p_{ij} \lt 1`$, so a candidate that is certain to be disliked is left out, and $`\bar R(0)`$
can be smaller than the mean loss of recommending every candidate. The jump condition holds when the
predicted dislike probabilities of the disliked candidates are almost surely distinct across all
users and items, since $`L_i`$ then jumps by $`1/m_i \le 1`$ at a time. In floating point the
condition is on the scores $`\mathrm{fl}(1 - p_{ij})`$ that the code compares (Proposition 20): two
distinct probabilities below $`2^{-54}`$ have the same score 1. Code:
[`experiments/crc_synthetic.py`](../experiments/crc_synthetic.py),
[`experiments/selection_condition.py`](../experiments/selection_condition.py); checked in
[`tests/test_theory.py`](../tests/test_theory.py).

*Proof.* (b) Given $`D`$ and $`r_{i\cdot}`$ the $`a_{ij}`$ are fixed, so
$`\mathbb{E}[L_i(\lambda)] = \frac{1}{m_i} \sum_{j \in C_i} \pi_{ij} a_{ij}(\lambda) = \frac{1}{m_i} \sum_{j \in A_i(\lambda)} \pi_{ij}`$,
and $`T_i(\lambda) = \lvert A_i(\lambda) \rvert / \lvert C_i \rvert`$; subtract. Under the stated
condition every term of the mean over $`A_i(\lambda)`$ is at most $`m_i / \lvert C_i \rvert`$.
(a) is (b) with $`\pi_{ij} = m_i / \lvert C_i \rvert`$.

(c) $`\hat\lambda`$ is a function of $`D`$ and $`(r_{i\cdot}, H_i)_{i \le n}`$. By the independence
assumption, conditioning on these and on $`r_{n+1,\cdot}`$ leaves the law of $`H_{n+1}`$ as it is
given $`D`$ and $`r_{n+1,\cdot}`$, so (a) or (b) applies at the fixed value $`\hat\lambda`$; take
expectations. The upper bound is Theorem 7, whose exchangeability follows from that of the pairs.

(d) If $`\varepsilon \lt 1/(n+1)`$ the right side is negative and there is nothing to prove. Otherwise
let $`\lambda'' = \inf\lbrace \lambda \in [0, 1] : \bar R(\lambda) \le \varepsilon - 1/(n+1) \rbrace`$,
which exists because $`\bar R(1) = 0`$. By right-continuity $`\bar R(\lambda'') \le \varepsilon - 1/(n+1)`$,
and since $`\frac{n}{n+1} \hat R_n \le \bar R`$, the calibration bound at $`\lambda''`$ is at most
$`\varepsilon`$; hence $`\hat\lambda \le \lambda''`$ and, the loss being non-increasing,
$`L_{n+1}(\hat\lambda) \ge L_{n+1}(\lambda'')`$. If $`\lambda'' \gt 0`$, then
$`\bar R \gt \varepsilon - 1/(n+1)`$ to its left and the jump at $`\lambda''`$ is at most
$`1/(n+1)`$, so $`\bar R(\lambda'') \ge \varepsilon - 2/(n+1)`$; if $`\lambda'' = 0`$,
$`\bar R(\lambda'') = \bar R(0)`$. Either way $`\bar R(\lambda'') \ge \min\lbrace \bar R(0), \varepsilon - 2/(n+1) \rbrace`$.
Finally $`\lambda''`$ is a symmetric function of the $`n+1`$ loss functions, so by exchangeability
$`\mathbb{E}[L_{n+1}(\lambda'')] = \mathbb{E}[\bar R(\lambda'')]`$. $`\blacksquare`$

Part (a) holds when ratings are missing at random: the observed set is then a uniform sample of all
items whatever the ratings, and by symmetry the held-out part is uniform on the rest. Under
self-selection it fails, and (b) gives the sign of the difference between the observed loss and the
catalogue risk. When the chance of rating an item grows with its rating and does not separate the
two disliked levels, every disliked item is under-sampled, (c) gives
$`\mathbb{E}[T_{n+1}(\hat\lambda)] \ge \mathbb{E}[L_{n+1}(\hat\lambda)]`$, and (d) bounds the latter
from below: the guarantee then gives no upper bound on the catalogue risk, and the catalogue risk is
at least about $`\varepsilon`$ unless the observed loss evaluated at $`\lambda = 0`$ is already
below the target. The boundary term cannot be dropped. If no candidate is ever disliked, every loss
is 0, $`\hat\lambda = 0`$ and $`\mathbb{E}[L_{n+1}(\hat\lambda)] = 0`$, which is below
$`\varepsilon - 2/(n+1)`$ once $`n + 1 \gt 2/\varepsilon`$.

When the choice of items depends on their covariates rather than on their ratings, no sign follows:
if users pick items with a low dislike probability and the ratings are then drawn from those
probabilities, (b) can be positive or negative depending on $`\lambda`$
([`tests/test_coat.py`](../tests/test_coat.py), `test_analysis_on_known_probabilities`, where the
rule is conservative at $`\varepsilon = 0.05`$ and exceeds $`\varepsilon = 0.15`$). In the synthetic
benchmark, selection weights include item popularity, so the uniform condition at the end of (b)
holds for almost no user at $`\gamma \le 1`$, while the condition at $`\lambda = 0`$ holds for every
user ([`results/selection_condition.md`](../results/selection_condition.md)). Under self-selection
the ratings that were never observed are also lower on average than newly drawn ones, so the
realised risk $`T_i`$ exceeds the fresh risk, the same sum with $`\Pr(r_{ij} \le 2)`$ in place of
the indicator, which is what a newly drawn rating would give. The synthetic study reports all three
quantities.

## 7. Optimal lists for the expected number of dislikes

**Proposition 10.** Let $`q_j = \Pr(r_{ij} \le 2)`$ for the candidate items of user $`i`$. Among
all lists $`S`$ of $`k`$ items, the expected share of disliked items,
$`\mathbb{E}\bigl[\frac{1}{k} \sum_{j \in S} \mathbf{1}\lbrace r_{ij} \le 2 \rbrace\bigr] = \frac{1}{k} \sum_{j \in S} q_j`$,
is smallest for the $`k`$ items with the smallest $`q_j`$. No independence between items is
needed. Code: the ranker `dislike` in `rasvm.rankers`.

*Proof.* The equality is linearity of expectation. If $`S`$ contains $`j`$ and omits $`l`$ with
$`q_l \lt q_j`$, swapping them lowers the sum by $`q_j - q_l`$; a list with no such pair consists of
$`k`$ smallest values. $`\blacksquare`$

So for the bad-hit rate, ranking by the dislike probability is the benchmark that any risk-aware
ranking has to be compared with, and $`\mathrm{CVaR}_\alpha`$ can only match it where the two orders
agree. Trading the mean rating against dislikes is the constrained problem of maximising
$`\sum_{j \in S} \mathbb{E}[r_{ij}]`$ subject to $`\frac{1}{k} \sum_{j \in S} q_j \le \varepsilon`$; the
penalty rankers $`\mathbb{E}[r] - \lambda q`$ are its Lagrangian relaxations.

## 8. Properties of lower-tail CVaR used by the library

Ratings are rewards, so $`\mathrm{CVaR}_\alpha`$ averages the lower tail and a larger value is
safer. In the sign convention of [Artzner, Delbaen, Eber and Heath (1999)](https://doi.org/10.1111/1467-9965.00068), the risk measure is
$`\rho(X) = -\mathrm{CVaR}_\alpha(X)`$, the expected shortfall of $`X`$. The statements below are
for distributions on a finite set of levels, as in Section 1, and for jointly distributed
integrable ratings in part (e).

**Proposition 11 (properties of $`\mathrm{CVaR}_\alpha`$).** Let $`P`$ and $`Q`$ be distributions
and $`0 \lt \alpha \le \beta \le 1`$.

(a) Level. $`\mathrm{CVaR}_\alpha(P) \le \mathrm{CVaR}_\beta(P)`$ and $`\mathrm{CVaR}_1(P)`$ is the
mean. The map $`\alpha \mapsto \alpha \, \mathrm{CVaR}_\alpha(P)`$ is continuous, convex and
piecewise linear on $`[0, 1]`$, so $`\mathrm{CVaR}_\alpha(P)`$ is continuous on $`(0, 1]`$, and
$`\lim_{\alpha \to 0} \mathrm{CVaR}_\alpha(P) = \min \lbrace v_j : p_j \gt 0 \rbrace`$.

(b) Translation and scale. If $`X`$ has distribution $`P`$, then
$`\mathrm{CVaR}_\alpha(a + sX) = a + s \, \mathrm{CVaR}_\alpha(X)`$ for all $`a \in \mathbb{R}`$ and $`s \ge 0`$.

(c) Stochastic dominance. If $`F_P \le F_Q`$ everywhere, then
$`\mathrm{CVaR}_\alpha(P) \ge \mathrm{CVaR}_\alpha(Q)`$ for every $`\alpha`$.

(d) Mixtures. $`\mathrm{CVaR}_\alpha\bigl(tP + (1-t)Q\bigr) \le t \, \mathrm{CVaR}_\alpha(P) + (1-t) \, \mathrm{CVaR}_\alpha(Q)`$
for $`t \in [0, 1]`$.

(e) Coherence. For jointly distributed integrable $`X`$ and $`Y`$,
$`\mathrm{CVaR}_\alpha(X + Y) \ge \mathrm{CVaR}_\alpha(X) + \mathrm{CVaR}_\alpha(Y)`$, so with (b) and (c),
$`-\mathrm{CVaR}_\alpha`$ is a coherent risk measure.

Code: `tailsvm.risk`; each part is checked in `tailsvm/python/tests/test_properties.py`.

*Proof.* Write $`q_P = F_P^{-1}`$, a non-decreasing step function on $`(0, 1]`$. (a) By the
definition, $`\alpha \, \mathrm{CVaR}_\alpha(P) = \int_0^\alpha q_P(t) \, dt`$, the integral of a
non-decreasing step function, which is continuous, convex and piecewise linear in $`\alpha`$, and the
average of a non-decreasing function over $`(0, \alpha]`$ does not decrease as $`\alpha`$ grows. At
$`\alpha = 1`$ the average is the mean, and as $`\alpha \to 0`$ it tends to $`q_P(0^{+})`$, the smallest
level with positive probability. (b) The quantile function of $`a + sX`$ is $`a + s \, q_P`$
for $`s \ge 0`$. (c) $`F_P \le F_Q`$ gives $`q_P \ge q_Q`$ pointwise. (d) By form (C) of Theorem 1,
$`\mathrm{CVaR}_\alpha(P) = \max_c \lbrace c - \frac{1}{\alpha} \mathbb{E}_P[(c - X)^{+}] \rbrace`$ is a
maximum of functions that are affine in $`P`$. (e) This is the subadditivity of expected
shortfall ([Acerbi and Tasche 2002](https://doi.org/10.1016/S0378-4266(02)00283-2)) applied to $`-X`$ and $`-Y`$. $`\blacksquare`$

Parts (a) to (c) and (e) are known; (d) is the convexity under mixtures noted after Theorem 1,
and it means that the CVaR of a mixture of two predicted distributions is at most the weighted
average of their CVaRs, though it can exceed the smaller of the two.
Ranking stability is Theorem 2 and Corollary 3. Strict order is kept by the lexicographic ranker:
items are sorted by $`\mathrm{CVaR}_\alpha`$ and only exact ties are broken by the mean, so if
$`\mathrm{CVaR}_\alpha(P_i) \gt \mathrm{CVaR}_\alpha(P_j)`$ then $`i`$ is ranked above $`j`$.

## 9. Edge cases of conformal risk control

**Proposition 12.** In the setting of Theorem 7, with the loss of Section 4 and the bound
$`B = 1`$:

(a) Feasibility. The set that defines $`\hat\lambda`$ is non-empty if and only if
$`\varepsilon \ge 1/(n+1)`$. When $`\varepsilon \lt 1/(n+1)`$, the convention $`\hat\lambda = 1`$
recommends nothing, so $`L_{n+1}(\hat\lambda) = 0`$ and the guarantee holds trivially.

(b) Attainment and boundaries. $`\hat R_n`$ is a non-increasing, right-continuous step function
whose jumps lie at the values $`1 - p_{ij}`$ of disliked candidates, so the infimum is a minimum,
attained at $`0`$ or at one of those values. A candidate with $`1 - p_{ij} = \hat\lambda`$ is not
kept. A candidate with $`p_{ij} = 0`$ is kept for every $`\lambda \lt 1`$, and one with
$`p_{ij} = 1`$ is never kept.

(c) Ties. Equal probabilities do not affect the upper bound of Theorem 7. The lower bound of
Proposition 9(d) assumes that every jump of the mean loss over the $`n + 1`$ users is at most
$`1/(n+1)`$. Each disliked candidate contributes at most $`1/(n+1)`$ to a jump, so the assumption
holds when the scores $`1 - p_{ij}`$ of disliked candidates are distinct, in floating point the
computed scores $`\mathrm{fl}(1 - p_{ij})`$, and it can fail with ties: if every user has one
candidate, all disliked and all with the same $`p \lt 1`$, and $`2/(n+1) \lt \varepsilon \lt 1`$,
then $`\hat\lambda = 1 - p`$, nothing is recommended, and the realised loss $`0`$ is below the bound
$`\min\lbrace 1, \varepsilon - 2/(n+1) \rbrace \gt 0`$.

Code: `tailsvm.conformal.ConformalRiskControl`, whose attribute `feasible_` reports (a); the
counterexample in (c) is a test in `tailsvm/python/tests/test_conformal.py`.

*Proof.* (a) Every $`L_i(1) = 0`$, so the condition at $`\lambda = 1`$ reads
$`1/(n+1) \le \varepsilon`$, and for $`\lambda \lt 1`$ its left side is at least $`1/(n+1)`$. (b) Each
indicator $`\mathbf{1}\lbrace 1 - p_{ij} \gt \lambda \rbrace`$ is non-increasing and right-continuous in
$`\lambda`$, and only disliked candidates carry weight. A non-increasing right-continuous function
attains the infimum of the set where it lies below a level, because that set is a closed
interval $`[\hat\lambda, 1]`$. The statements on boundaries are the strict inequality in the rule.
(c) The upper bound uses only that each $`L_i`$ is bounded, non-increasing and right-continuous.
In the example $`\hat R_n(\lambda) = 1`$ for $`\lambda \lt 1 - p`$ and $`0`$ from $`1 - p`$ on, and the
condition fails below $`1 - p`$ because $`n/(n+1) + 1/(n+1) = 1 \gt \varepsilon`$. $`\blacksquare`$

## 10. Support vector classification by regularised CVaR minimisation

**Setting.** Data $`(x_i, y_i)`$, $`i = 1, \dots, n`$, with $`x_i \in \mathbb{R}^d`$ and
$`y_i \in \lbrace -1, +1 \rbrace`$, a linear score $`f(x) = w^{\top} x + b`$, hinge losses
$`\ell_i = (1 - y_i f(x_i))^{+}`$, a level $`\alpha \in (0, 1]`$ and $`C \gt 0`$. The upper-tail CVaR of
the losses is the mean of their largest $`\alpha`$-fraction,

```math
\mathrm{CVaR}^{\uparrow}_\alpha(\ell) = \min_{c \in \mathbb{R}} \Bigl\lbrace c + \frac{1}{\alpha n} \sum_{i=1}^{n} (\ell_i - c)^{+} \Bigr\rbrace ,
```

which is form (C) of Theorem 1 applied to $`-\ell`$. The CVaR-SVM solves

```math
\text{(P0)} \qquad \min_{w, b} \; J(w, b) = \frac{1}{2} \lVert w \rVert^2 + C \, \mathrm{CVaR}^{\uparrow}_\alpha\bigl(\ell(w, b)\bigr) .
```

Without an intercept, fix $`b = 0`$ and drop every statement about $`b`$ below, together with the
constraint $`\sum_i \lambda_i y_i = 0`$.

**Lemma 13 (reformulation).** The infimum over $`c`$ may be restricted to $`c \ge 0`$ for every
$`\alpha \in (0, 1]`$. With $`\rho = 1 - c`$, problem (P0) is equivalent to the convex quadratic
program

```math
\text{(P)} \qquad \min_{w, b, \rho, \xi} \; \frac{1}{2} \lVert w \rVert^2 + C (1 - \rho) + \frac{C}{\alpha n} \sum_{i=1}^{n} \xi_i
\quad \text{s.t.} \quad y_i (w^{\top} x_i + b) \ge \rho - \xi_i , \;\; \xi_i \ge 0 , \;\; \rho \le 1 ,
```

in the sense that $`(w, b)`$ solves (P0) if and only if $`(w, b, \rho, \xi)`$ solves (P) for some
$`\rho`$ and $`\xi`$, and the optimal values agree.

*Proof.* For $`c \lt 0`$ every $`\ell_i - c \gt 0`$, so the objective in $`c`$ is
$`c (1 - 1/\alpha) + \frac{1}{\alpha n} \sum_i \ell_i`$, which does not increase when $`c`$ is raised
to $`0`$ because $`1 - 1/\alpha \le 0`$. For $`c \ge 0`$,
$`(\ell_i - c)^{+} = \bigl(\max(-c, 1 - c - y_i f(x_i))\bigr)^{+} = (\rho - y_i f(x_i))^{+}`$, and at
the optimum of (P) each $`\xi_i`$ equals $`(\rho - y_i f(x_i))^{+}`$. $`\blacksquare`$

**Theorem 14 (dual, strong duality and optimality conditions).** The dual of (P) is

```math
\text{(D)} \qquad \max_{\lambda} \; \sum_{i=1}^{n} \lambda_i - \frac{1}{2} \Bigl\lVert \sum_{i=1}^{n} \lambda_i y_i x_i \Bigr\rVert^2
\quad \text{s.t.} \quad 0 \le \lambda_i \le \frac{C}{\alpha n} , \;\; \sum_{i=1}^{n} \lambda_i y_i = 0 , \;\; \sum_{i=1}^{n} \lambda_i \le C .
```

Both problems have solutions and their optimal values are equal. A primal point
$`(w, b, \rho, \xi)`$ and a dual point $`\lambda`$ are both optimal if and only if they are feasible and

```math
w = \sum_i \lambda_i y_i x_i , \quad
\lambda_i \bigl(y_i f(x_i) - \rho + \xi_i\bigr) = 0 , \quad
\Bigl(\frac{C}{\alpha n} - \lambda_i\Bigr) \xi_i = 0 , \quad
\Bigl(C - \sum_i \lambda_i\Bigr) (1 - \rho) = 0 .
```

*Proof.* Attach $`\lambda_i \ge 0`$ to the margin constraints, $`\mu_i \ge 0`$ to $`\xi_i \ge 0`$ and
$`\eta \ge 0`$ to $`\rho \le 1`$. The Lagrangian is minimised over the primal variables only if
$`w = \sum_i \lambda_i y_i x_i`$, $`\sum_i \lambda_i y_i = 0`$, $`\mu_i = C/(\alpha n) - \lambda_i`$
and $`\eta = C - \sum_i \lambda_i`$; substituting gives the objective of (D), and $`\mu_i \ge 0`$,
$`\eta \ge 0`$ give its constraints. The primal is feasible, with $`w = 0`$, $`b = 0`$,
$`\rho = 0`$, $`\xi = 0`$, and its objective is bounded below by $`0`$, since $`\rho \le 1`$. A convex
quadratic program that is feasible and bounded below attains its minimum (the Frank and Wolfe
theorem), and for linear constraints Lagrangian duality holds without a constraint
qualification, so (D) attains the same value. The conditions are complementary slackness for the
three multipliers together with stationarity. $`\blacksquare`$

**Proposition 15 (existence, uniqueness and counts).** (P0) has a solution. The weight vector
$`w^{\star}`$ is unique, and so are the optimal value and the CVaR of the hinge losses at the solution. Let
$`\lambda^{\star}`$ solve (D), $`s^{\star} = \sum_i \lambda^{\star}_i`$, $`E`$ the set of margin errors
($`y_i f(x_i) \lt \rho^{\star}`$) and $`S`$ the set of support vectors ($`\lambda^{\star}_i \gt 0`$). Then
$`\lvert E \rvert \le \alpha n s^{\star} / C \le \alpha n`$, and if $`\rho^{\star} \lt 1`$ then
$`s^{\star} = C`$ and $`\lvert S \rvert \ge \alpha n`$. The intercept and $`\rho^{\star}`$ are unique when
the support vectors with $`0 \lt \lambda^{\star}_i \lt C/(\alpha n)`$ fix them through
$`y_i f(x_i) = \rho^{\star}`$, and otherwise form a polytope cut out by the conditions of Theorem 14.

*Proof.* Existence is Theorem 14 with Lemma 13. The objective of (P) is strictly convex in
$`w`$ and the feasible set is convex, so two solutions with different $`w`$ would have a midpoint
with a smaller objective. If $`i \in E`$ then $`\xi_i \gt 0`$, so
$`\lambda^{\star}_i = C/(\alpha n)`$ and $`s^{\star} \ge \lvert E \rvert C/(\alpha n)`$. If
$`\rho^{\star} \lt 1`$, the last condition gives $`s^{\star} = C`$, and since every
$`\lambda^{\star}_i \le C/(\alpha n)`$, at least $`\alpha n`$ of them are positive. For fixed
$`w^{\star}`$ and $`\lambda^{\star}`$ the conditions are linear in $`(b, \rho)`$. $`\blacksquare`$

The counts are the $`\nu`$-property of [Schölkopf, Smola, Williamson and Bartlett (2000)](https://doi.org/10.1162/089976600300015565),
Proposition 5, here with $`\nu = \alpha`$ and capped by $`\rho \le 1`$: the level $`\alpha`$ bounds the
share of margin errors from above and, when the cap does not bind, the share of support vectors
from below.

**Proposition 16 (condition for a trivial solution).** For a finite set
$`Z = \lbrace z_1, \dots, z_k \rbrace`$ and $`\mu \ge 1/k`$, let
$`\mathrm{RCH}(Z, \mu) = \lbrace \sum_i u_i z_i : u_i \in [0, \mu], \sum_i u_i = 1 \rbrace`$ be its
reduced convex hull, the whole convex hull when $`\mu \ge 1`$. Let $`X_{+}`$ and $`X_{-}`$ be the
two classes, of sizes $`n_{+}, n_{-} \ge 1`$, and

```math
\mu = \max\Bigl( \frac{2}{\alpha n}, \frac{1}{\min(n_{+}, n_{-})} \Bigr) .
```

With an intercept, $`w^{\star} = 0`$ if and only if $`\mathrm{RCH}(X_{+}, \mu) \cap \mathrm{RCH}(X_{-}, \mu) \ne \emptyset`$.
Without an intercept, $`w^{\star} = 0`$ if and only if
$`0 \in \mathrm{RCH}(\lbrace y_i x_i \rbrace, 1/(\alpha n))`$.

*Proof.* Write the objective of (P), minimised over $`\xi`$, as $`\frac{1}{2} \lVert w \rVert^2 + L(w, b, \rho)`$
with $`L`$ convex and piecewise linear. At a point with $`w = 0`$ the quadratic term has zero
directional derivative, so such a point minimises the objective if and only if it minimises
$`L`$; since $`w^{\star}`$ is unique, $`w^{\star} = 0`$ if and only if $`L`$ attains its minimum at a point
with $`w = 0`$. Both minimisations are linear programs. By the derivation of Theorem 14 without
the quadratic term, the minimum of $`L`$ equals
$`\max \lbrace \sum_i \lambda_i : \lambda \in \Lambda, \sum_i \lambda_i y_i x_i = 0 \rbrace`$, where
$`\Lambda`$ is the feasible set of (D), and the minimum of $`L`$ with $`w = 0`$ equals
$`\max \lbrace \sum_i \lambda_i : \lambda \in \Lambda \rbrace = \bar s`$. With an intercept,
$`\bar s = \min\bigl(C, 2 C \min(n_{+}, n_{-}) / (\alpha n)\bigr)`$, because each class carries half
of $`\sum_i \lambda_i`$ and each $`\lambda_i \le C/(\alpha n)`$. So $`w^{\star} = 0`$ if and only if some
$`\lambda \in \Lambda`$ has $`\sum_i \lambda_i = \bar s`$ and $`\sum_i \lambda_i y_i x_i = 0`$. Dividing
each class's multipliers by $`\bar s / 2`$ turns them into weights $`u_i \le 2 C / (\alpha n \bar s) = \mu`$
that sum to one, and the last equation says that the two weighted means coincide. Without an
intercept, $`\bar s = C`$ and the same division by $`C`$ gives weights at most $`1/(\alpha n)`$. $`\blacksquare`$

So the level $`\alpha`$ plays the part of $`\nu`$ in the geometry of
[Crisp and Burges (1999)](https://papers.nips.cc/paper/1687-a-geometric-interpretation-of-v-svm-classifiers).
The weights may reach $`2/(\alpha n)`$, so a small $`\alpha`$ gives large reduced hulls, which meet
when the classes overlap, and the solution is then trivial: at a small level the CVaR is determined
by the observations attaining the largest hinge losses under a linear decision function, and when
every such function gives a loss of at least 1 to at least $`\alpha n`$ observations, every
$`(w, b)`$ has $`\mathrm{CVaR}^{\uparrow}_\alpha(\ell) \ge 1`$, the value attained by $`w = 0`$ and
$`b = 0`$, so that $`w^{\star} = 0`$. As $`\alpha`$ grows the hulls shrink, until at
$`\alpha = 2 \min(n_{+}, n_{-}) / n`$ the weight cap reaches $`1/\min(n_{+}, n_{-})`$, the smaller
class is represented by its mean alone, and beyond it the condition for a trivial solution no longer
changes. That threshold is the largest feasible $`\nu`$ of
[Chang and Lin (2001)](https://doi.org/10.1162/089976601750399335), Lemma 1.

**Theorem 17 (relation to the soft-margin SVM and the $`\nu`$-SVM).**

(a) For $`\alpha = 1`$, (P0) is the soft-margin SVM with penalty $`C/n`$ on the summed hinge loss.

(b) Let $`\alpha \lt 1`$, and let $`w_\nu`$ be the unique weight vector of the $`\nu`$-SVM
$`\min \frac{1}{2} \lVert w \rVert^2 - \nu \rho + \frac{1}{n} \sum_i \xi_i`$ (same constraints, with
$`\rho`$ free) at $`\nu = \alpha`$, when it has a solution. If it has a solution with
$`\rho_\nu \le \alpha / C`$, then $`w^{\star} = (C/\alpha) \, w_\nu`$. Otherwise, including when it has no
solution, every solution of (P)
has $`\rho^{\star} = 1`$, and $`w^{\star}`$ is the weight vector of the soft-margin SVM with penalty
$`C/(\alpha n)`$.

(c) For $`\alpha n \le 1`$, $`\mathrm{CVaR}^{\uparrow}_\alpha(\ell) = \max_i \ell_i`$ and (P0) minimises
$`\frac{1}{2} \lVert w \rVert^2 + C \max_i \ell_i`$.

*Proof.* (a) $`\mathrm{CVaR}^{\uparrow}_1`$ is the mean. (c) The largest $`\alpha`$-fraction of $`n`$
equal weights $`1/n`$ is a fraction of the largest loss. (b) Substitute $`(w, b, \rho, \xi) = t \, (w', b', \rho', \xi')`$
with $`t = C/\alpha`$ in (P). Since $`C t = t^2 \alpha`$ and $`C t / (\alpha n) = t^2 / n`$, the objective
becomes $`t^2 \bigl(\frac{1}{2} \lVert w' \rVert^2 - \alpha \rho' + \frac{1}{n} \sum_i \xi'_i\bigr) + C`$,
so (P) is the $`\nu`$-SVM at $`\nu = \alpha`$, scaled, with the extra constraint
$`\rho' \le r = \alpha / C`$. If some $`\nu`$-SVM solution satisfies it, that solution is optimal
for the constrained problem, and by uniqueness of $`w`$ in both, $`w^{\star} = t w_\nu`$. Otherwise let
$`z_c`$ solve the constrained problem and suppose $`\rho'_c \lt r`$. The constraint is then inactive
near $`z_c`$, so $`z_c`$ is a local, hence global, minimiser of the convex unconstrained problem,
which then has a solution with $`\rho' \lt r`$, against the assumption. So $`\rho'_c = r`$, that is $`\rho^{\star} = 1`$, and with $`\rho = 1`$ problem (P) is
$`\frac{1}{2} \lVert w \rVert^2 + \frac{C}{\alpha n} \sum_i (1 - y_i f(x_i))^{+}`$. $`\blacksquare`$

That the $`\nu`$-SVM minimises a CVaR of the margin is due to [Takeda and Sugiyama (2008)](https://doi.org/10.1145/1390156.1390289).
Theorem 17(b) is the version for the CVaR of the hinge loss, where the hinge's kink at zero
becomes the cap $`\rho \le 1`$ and splits the solutions into the three regimes tested in
`tailsvm/python/tests/test_cvar_svm.py`: the scaled $`\nu`$-SVM, the soft-margin SVM with penalty
$`C/(\alpha n)`$, and, by Proposition 16, $`w^{\star} = 0`$.

**Remark 18 (computation and certificates).** (P) is a convex quadratic program in $`n + d + 2`$
variables with $`2n + 1`$ linear constraints. `tailsvm.CVaRSVM` solves it with the interior-point
solver Clarabel through cvxpy; a dense interior-point step costs $`O\bigl((n + d)^3\bigr)`$ in
general, and the dual (D) has the box, one equality and one inequality of the $`\nu`$-SVM dual, for
which decomposition methods with $`O(nd)`$ work per iteration exist
([Chang and Lin 2001](https://doi.org/10.1162/089976601750399335)). The solver returns approximate
primal and dual points, and the fit reports, in floating point, the residual of each condition of
Theorem 14 and a duality gap (`diagnostics_`). These floating-point diagnostics do not constitute
rigorous optimality certificates: rounding in the repair of the multipliers and in the two objective
values can make the computed gap smaller than the true one. A certificate requires the inequality of
Proposition 21 evaluated exactly, which `CVaRSVM.certify` does.

## 11. Exact and floating-point guarantees

The results above are statements about real numbers. The library computes in IEEE double arithmetic,
and this section states the guarantees that hold there. The model is binary floating point with
precision $`p`$, round to nearest and gradual underflow, as in IEEE 754 binary16, binary32 and
binary64 ([IEEE 754-2019](https://standards.ieee.org/standard/754-2019/)), with unit roundoff
$`u = 2^{-p}`$ and smallest positive number $`\eta`$; for binary64, $`u = 2^{-53}`$ and
$`\eta = 2^{-1074}`$. Write $`\mathrm{fl}(\cdot)`$ for a computed value and
$`\gamma_m = m u / (1 - m u)`$ for $`m u \lt 1`$. Following
[Higham (2002)](https://doi.org/10.1137/1.9780898718027), Chapters 2 to 4, an addition or
subtraction gives $`\mathrm{fl}(a \pm b) = (a \pm b)(1 + \delta)`$ with
$`\lvert \delta \rvert \le u`$, also when the result is subnormal, and a product or quotient that
does not overflow gives $`\mathrm{fl}(a \circ b) = (a \circ b)(1 + \delta) + e`$ with
$`\lvert \delta \rvert \le u`$, $`\lvert e \rvert \le \eta/2`$ and $`\delta e = 0`$. A sum of $`m`$
non-negative numbers added left to right is $`\sum_i a_i (1 + \theta_i)`$ with
$`\lvert \theta_i \rvert \le \gamma_{m-1}`$, and products of such factors combine as
$`(1 + \theta_a)(1 + \theta_b) = 1 + \theta_{a+b}`$, with $`\gamma_a + \gamma_b \le \gamma_{a+b}`$.

**Input contract.** Levels are accepted when they are finite and strictly increasing and their
computed spread $`\mathrm{fl}(v_K - v_1)`$ is at most half the largest float. A row $`q`$ is
accepted when every entry is finite and at least $`-\tau`$ and $`\lvert \mathrm{fl}(\sum_j q_j) - 1 \rvert \le \tau`$,
with $`\tau = 10^{-9}`$ in binary64. It stands for $`p^{\star} = q^{+} / \sum_j q_j^{+}`$, the exact
normalisation of its clipped entries, and every result is a statement about $`p^{\star}`$. Results
are returned in their exact range (means and CVaRs in $`[v_1, v_K]`$, probabilities in $`[0, 1]`$),
and since the exact value lies in that range, the projection never moves a computed value away
from it. The full contract, shared by the three implementations, is
[`tailsvm/SPEC.md`](../tailsvm/SPEC.md).

**Theorem 19 (rounding error of the CVaR kernel).** For accepted levels and row and
$`\alpha \in (0, 1]`$, let the kernel compute $`s = \mathrm{fl}(\sum_j q_j^{+})`$, $`p_j = \mathrm{fl}(q_j^{+}/s)`$, the prefix
sums $`F_j = \mathrm{fl}(F_{j-1} + p_j)`$, $`r_j = \min(\mathrm{fl}(F_j/\alpha), 1)`$, the terms
$`t_j = \mathrm{fl}\bigl(\mathrm{fl}(v_{j+1} - v_j) \, r_j\bigr)`$ and their left-to-right sum $`S`$ for $`j \lt K`$, and return
$`\hat c`$, the value $`\mathrm{fl}(v_K - S)`$ projected onto $`[v_1, v_K]`$. Write $`\Delta = v_K - v_1`$ for the exact
spread. If $`3Ku \lt 1`$, then

```math
\bigl\lvert \hat c - \mathrm{CVaR}_\alpha(p^{\star}) \bigr\rvert
\le \gamma_{3K} \, \Delta + u \max(\lvert v_1 \rvert, \lvert v_K \rvert) + 3 K \eta \Bigl(1 + \frac{\Delta}{\alpha}\Bigr) ,
```

and in every case $`\lvert \hat c - \mathrm{CVaR}_\alpha(p^{\star}) \rvert \le \Delta`$, since both values lie in $`[v_1, v_K]`$.

Outside the subnormal range the last term is negligible and the bound has no factor $`1/\alpha`$,
although $`\mathrm{CVaR}_\alpha`$ is $`1/\alpha`$-Lipschitz in $`W_1`$. Code: `cvar_rounding_bound` in all three languages
evaluates the right side in exact rational arithmetic, with the levels and $`\alpha`$ read at their
exact values, and returns the smallest float not below it, or infinity, so the returned number
is a bound by construction and needs no rounding argument of its own. When $`3Ku \ge 1`$, where
$`\gamma_{3K}`$ is undefined, it returns $`\Delta`$ rounded up; in binary64 that needs $`K \gt 3 \cdot 10^{15}`$ levels,
in binary16 only $`K \ge 683`$. Julia's `BigFloat` is treated in the Remark below.

*Proof.* Write $`\sigma = \sum_j q_j^{+}`$ and $`F^{\star}_j`$, $`r^{\star}_j = \min(F^{\star}_j/\alpha, 1)`$ for the exact
quantities of $`p^{\star}`$, so that $`\mathrm{CVaR}_\alpha(p^{\star}) = v_K - S^{\star}`$ with
$`S^{\star} = \sum_{j \lt K} (v_{j+1} - v_j) r^{\star}_j`$ by form (B).

(i) $`s = \sigma (1 + \theta)`$ with $`\lvert \theta \rvert \le \gamma_{K-1}`$, so $`p_j = p^{\star}_j (1 + \phi_j) + e_j`$ with
$`\lvert \phi_j \rvert \le \gamma_K`$ and $`\lvert e_j \rvert \le \eta/2`$.

(ii) The prefix sums are sums of non-negative terms, so
$`F_j = F^{\star}_j + a_j + \epsilon_j`$ with $`\lvert a_j \rvert \le \gamma_{2K-2} F^{\star}_j`$ and $`\lvert \epsilon_j \rvert \le j \eta`$.
Dividing by $`\alpha`$, $`\mathrm{fl}(F_j / \alpha) = (F^{\star}_j / \alpha)(1 + \psi_j) + \epsilon'_j`$ with
$`\lvert \psi_j \rvert \le \gamma_{2K-1}`$ and $`\lvert \epsilon'_j \rvert \le K \eta / \alpha`$; an overflow to $`+\infty`$ can only
occur when $`F^{\star}_j / \alpha \gt 1`$, where $`r_j = r^{\star}_j = 1`$.

(iii) For $`y \ge 0`$, $`\lvert \min(y (1 + \psi) + \epsilon, 1) - \min(y, 1) \rvert \le \lvert \psi \rvert + \lvert \epsilon \rvert`$: the map
$`x \mapsto \min(x, 1)`$ is 1-Lipschitz, which handles $`\epsilon`$; if $`y \le 1`$ the remaining
difference is at most $`y \lvert \psi \rvert \le \lvert \psi \rvert`$, and if $`y \gt 1`$ both minima lie in
$`[1 - \lvert \psi \rvert, 1]`$. Hence $`\lvert r_j - r^{\star}_j \rvert \le \gamma_{2K-1} + K \eta / \alpha`$. The relative
error of $`F_j`$ becomes an absolute error of $`r_j`$ that does not grow as $`\alpha`$ shrinks,
because $`r^{\star}_j`$ differs from 1 only where $`F^{\star}_j \lt \alpha`$.

(iv) The gaps are computed with one rounding each, a subtraction with no absolute error, and are
finite because the computed spread is. With the product and the sum of $`K - 1`$ non-negative
terms, $`S = \sum_j (v_{j+1} - v_j) r_j (1 + \theta'_j) + e`$ with $`\lvert \theta'_j \rvert \le \gamma_K`$ and $`\lvert e \rvert \le K \eta`$.
Since $`0 \le r_j \le 1`$ and the exact gaps sum to $`\Delta`$,

```math
\lvert S - S^{\star} \rvert \le \sum_j (v_{j+1} - v_j) \bigl( \lvert r_j - r^{\star}_j \rvert + r_j \lvert \theta'_j \rvert \bigr) + K \eta
\le \Delta \bigl(\gamma_{2K-1} + \gamma_K\bigr) + \Delta \frac{K \eta}{\alpha} + K \eta
\le \gamma_{3K-1} \Delta + K \eta \Bigl(1 + \frac{\Delta}{\alpha}\Bigr) ,
```

using $`\gamma_a + \gamma_b \le \gamma_{a+b}`$.

(v) $`\mathrm{fl}(v_K - S) = (v_K - S)(1 + \delta)`$, and $`\lvert v_K - S \rvert \le \max(\lvert v_1 \rvert, \lvert v_K \rvert) + \lvert S - S^{\star} \rvert`$
because $`v_K - S^{\star} \in [v_1, v_K]`$. The error is therefore at most
$`(1 + u)\lvert S - S^{\star} \rvert + u \max(\lvert v_1 \rvert, \lvert v_K \rvert)`$, which is at most the bound, since
$`(1 + u)\gamma_{3K-1} \le \gamma_{3K}`$ and $`(1 + u) K \le 3K`$. The final projection onto $`[v_1, v_K]`$, a convex set
containing the exact value, does not increase the error, and it gives the bound $`\Delta`$ that holds
whatever $`K u`$. $`\blacksquare`$

**Remark (working type and arbitrary precision).** Every implementation converts the levels,
the row and $`\alpha`$ to one working type before any check, and the theorem is a statement about
the converted values: binary64 in Python and Rust, and in Julia the promotion of the three
argument types (`working_type`), so a `Float32` row with `Float64` levels is computed and
bounded in binary64, and the bound is evaluated with the $`u`$ and $`\eta`$ of that type. Julia's
`BigFloat` (MPFR) has no subnormals, so an addition or subtraction whose result lies below the
smallest positive number $`\eta`$ carries an absolute error of at most $`\eta/2`$, which the model
above excludes. Counting these errors in steps (i) to (v): the clipped sum satisfies $`s \ge 1/2`$, since an
accepted row sums to within the tolerance of 256 ulps of 1 and Julia refuses a working type with
fewer than 11 bits, for which that tolerance would exceed $`1/4`$; it gains at most
$`K \eta`$, a relative error of $`2K\eta`$ that moves each $`r_j`$ by at most $`2K\eta (1 + \gamma_{3K})`$; the prefix sums gain at
most $`K\eta/2`$, which moves each $`r_j`$ by at most $`K \eta/\alpha`$; the gaps, the sum $`S`$ and the final subtraction gain
at most $`K\eta`$, $`K\eta`$ and $`\eta`$. With $`\gamma_{3K} \le 1`$ (otherwise the bound exceeds $`\Delta`$ and holds trivially) and
$`\alpha \le 1`$, the extra error is at most $`4\Delta K\eta + \Delta K\eta/\alpha + 3K\eta \le 5 K \eta (1 + \Delta/\alpha)`$. Hence the bound
holds for `BigFloat` with the constant 3 of the last term replaced by 8, and Julia evaluates it
at the current precision with every operation rounded upwards and the one denominator
$`1 - 3Ku`$ rounded downwards, so that the returned number is not below the exact expression.

The bound is tested against exact rational values on adversarial rows in the three languages
(levels from $`10^{-300}`$ to $`10^{300}`$, masses and levels at the subnormal limit, $`\alpha`$ down to
$`10^{-300}`$); over 3,000 random rows of this kind the largest error was 15% of the bound
([`tailsvm/scripts/rounding_study.py`](../tailsvm/scripts/rounding_study.py)). The variational
form (C), computed as $`\max_k \lbrace v_k - \sum_{j \lt k} (v_{j+1} - v_j) \, \mathrm{fl}(F_j / \alpha) \rbrace`$, is an
independent check: at the quantile index the same argument applies, and at any other index the
computed value lies below the exact CVaR unless its own sum is small. The tests hold it within
twice the bound; we state no separate theorem for it.

**Corollary (ranking in floating point).** Write $`B`$ for the bound of Theorem 19. If two rows on
the same levels have computed CVaRs that differ by more than $`2B`$, their exact CVaRs are in the
same order. Hence the following procedure returns the dense ranks of the exact pairs
$`(\mathrm{CVaR}_\alpha(p^{\star}), \mathbb{E}[p^{\star}])`$ in lexicographic order, for every accepted input: sort
the computed CVaRs, split the sorted sequence wherever the computed difference of two
neighbours exceeds $`2B`$, and inside every part of two or more rows compare the exact pairs in
rational arithmetic. The CVaR ranker of the library is this procedure. With a tolerance
$`\tau \gt 0`$ the ranker instead maps each computed value $`x`$ to its cell $`\lfloor x/\tau + 1/2 \rfloor`$, computed
exactly, and an infinite value to itself. Two values more than $`\tau`$ apart are then in different
cells and are never reversed, whatever their size, and two values within $`\tau`$ may share a cell or
not. The cells are computed in floating point where that is safe: with $`t = \mathrm{fl}(\mathrm{fl}(x/\tau) + 1/2)`$,
if $`t`$ is further than the computed margin $`M \approx 4u(\lvert t \rvert + 1) + \eta`$ from both neighbouring integers, then
$`\lfloor t \rfloor`$ is the exact cell; every other cell is computed in rational arithmetic. The condition
forces $`\lvert t \rvert \lt 2^{52}`$, since every float of at least that size is an integer.

*Proof.* The first claim is the triangle inequality. Since $`2B`$ is a float and rounding is
monotone, a computed difference above $`2B`$ means an exact difference of the computed values
above $`2B`$. The computed values are sorted, so two rows in different parts are more than $`2B`$
apart, and by the first claim every row of a later part has the larger exact CVaR. Two rows with
equal exact CVaRs have computed values at most $`2B`$ apart, so every neighbour difference
between them is at most $`2B`$ and they lie in one part, where the exact pairs decide. For the
grid, if $`b - a \gt \tau`$ then $`b/\tau + 1/2 \gt a/\tau + 1/2 + 1`$, so the exact floors differ.

For the float shortcut, write $`r = x/\tau`$, $`T = r + 1/2`$, $`q = \mathrm{fl}(r)`$ and $`t = \mathrm{fl}(q + 1/2)`$; a
quotient that overflows gives an infinite $`t`$, which goes to the exact path. The quotient
satisfies $`\lvert q - r \rvert \le u \lvert r \rvert + \eta/2`$ and the sum has no absolute error, so
$`t = (q + 1/2)(1 + \delta)`$ with $`\lvert \delta \rvert \le u`$ and $`\lvert q + 1/2 \rvert \le \lvert t \rvert / (1 - u)`$. Hence

```math
\lvert t - T \rvert \le \lvert q - r \rvert + u \lvert q + \tfrac12 \rvert
\le u \bigl( \lvert t \rvert + \lvert t - T \rvert + \tfrac12 \bigr) + \frac{\eta}{2} + \frac{u \lvert t \rvert}{1 - u},
```

using $`\lvert r \rvert \le \lvert T \rvert + 1/2 \le \lvert t \rvert + \lvert t - T \rvert + 1/2`$, and solving for $`\lvert t - T \rvert`$,

```math
\lvert t - T \rvert \le \frac{1}{1 - u} \Bigl( \frac{2 - u}{1 - u} \, u \lvert t \rvert + \frac{u + \eta}{2} \Bigr)
\le 2.0000001 \, u \lvert t \rvert + 0.51 \, u + 0.51 \, \eta
```

for $`u = 2^{-53}`$. The code computes the margin $`M = \mathrm{fl}(\mathrm{fl}(4u \cdot \mathrm{fl}(\lvert t \rvert + 1)) + \eta)`$, a float with
$`M \ge (1 - u)^3 \bigl( 4u(\lvert t \rvert + 1) + \eta \bigr) \ge 3.99 \, u (\lvert t \rvert + 1) + 0.99 \, \eta`$, which exceeds the bound
on $`\lvert t - T \rvert`$ for every $`t`$. With $`f = \lfloor t \rfloor`$, it accepts the float cell when the computed
$`\mathrm{fl}(t - f)`$ and $`\mathrm{fl}(f + 1 - t)`$ both exceed $`M`$. Rounding is monotone and $`M`$ is a float, so
$`\mathrm{fl}(y) \gt M`$ implies $`y \gt M`$; and $`f + 1`$ is exact, because the test can only pass for $`\lvert t \rvert \lt 2^{52}`$:
every float of at least that size is an integer, so $`t - f = 0`$ there. The two exact distances from
$`t`$ to $`f`$ and to $`f + 1`$ therefore exceed $`M \gt \lvert t - T \rvert`$, so $`T`$ lies strictly between $`f`$ and $`f + 1`$ and
$`\lfloor T \rfloor = f`$, the exact cell. $`\blacksquare`$

Cells computed in floating point alone are insufficient. With $`a = -24.503174978190223`$,
$`b = -21.620448510167844`$ and $`\tau = 2.882726468022379`$, the difference $`b - a`$ exceeds
$`\tau`$ by about $`9 \cdot 10^{-16}`$, yet $`\mathrm{fl}(a/\tau)`$ rounds up to $`-8.5`$ and both
float cells are $`-8`$, while the exact cells are $`-9`$ and $`-8`$; a ranker on the float cells
puts $`a`$ first when the secondary key prefers it. Such pairs occur next to powers of two, where
the spacing of the floats changes between $`a/\tau`$ and $`b/\tau`$; the regression tests generate
them.

The bound is close to the rounding error of form (B) in the worst case. On levels $`(0, 1, 10^{18})`$
at $`\alpha = 0.5`$, the rows $`(0, 1, 0)`$ and $`(\tfrac12, 0, \tfrac12)`$ have exact CVaRs 1 and 0, and both
computed CVaRs are 0, within $`B \approx 1110`$, because $`v_K - S`$ cancels. A ranker that broke this tie
by the computed means would put the second row first; the procedure above computes both pairs
exactly and does not. With ordinary levels $`B`$ is about $`10^{-15}`$ times the spread, so only rows
whose CVaRs are tied or nearly tied are evaluated exactly, and identical rows share one
evaluation.

One case needs no exact CVaR. If $`p^{\star}_1 \ge \alpha`$, then $`F_j \ge \alpha`$ for every $`j`$, every term of form (B)
is $`d_j`$ and $`\mathrm{CVaR}_\alpha(p^{\star}) = v_1`$ exactly. By step (i) of Theorem 19 the normalised first
probability is $`p_1 = p^{\star}_1(1 + \phi) + e`$ with $`\lvert \phi \rvert \le \gamma_K`$ and $`\lvert e \rvert \le \eta/2`$, so
$`p_1 \ge \alpha(1 + \gamma_K) + \eta/2`$ implies $`p^{\star}_1 \ge \alpha`$. The rankers evaluate this threshold exactly and
round it up; when every row of a part passes it, every exact CVaR in the part is $`v_1`$, and the
part is ordered by its exact means, which are separated in floating point exactly as the CVaRs
are, with the bound of Proposition 22 in place of $`B`$, and compared in exact arithmetic only
where neighbouring computed means are within twice that bound. On rating-like data at small
$`\alpha`$ this is the common case: half the rows of a random sample put at least $`\alpha`$ on the lowest
rating, and they are ranked in floating point.

**Proposition 20 (conformal risk control without a rounding term).** Let every candidate's
score be the float $`s_{ij} = \mathrm{fl}(1 - p_{ij})`$, kept when $`s_{ij} \gt \lambda`$, and let $`\varepsilon`$ be read
at its exact value. Write $`C_m(\lambda)`$ for the number of disliked candidates with $`s_{ij} \gt \lambda`$
among users with $`m`$ candidates. Then

```math
\frac{n}{n+1} \hat R_n(\lambda) + \frac{1}{n+1} \le \varepsilon
\iff \sum_m \frac{C_m(\lambda)}{m} + 1 \le \varepsilon (n + 1),
```

a comparison of rational numbers that the code makes exactly, and `ConformalRiskControl.fit`
returns exactly the threshold of Theorem 7 for these scores. Since $`p \mapsto \mathrm{fl}(1 - p)`$ is a
fixed function applied to each user's probabilities, exchangeable users give exchangeable loss
functions, and $`\mathbb{E}[L_{n+1}(\hat\lambda)] \le \varepsilon`$ holds as stated when `keep` uses the same
scores. Python and Rust convert every probability to binary64 first, so one function serves
calibration and selection. Julia computes each score in the type of its own user's
probabilities, which is the score that `keep` computes for that user, and decides the threshold
on those scores held exactly in a common type, refusing a score that the type cannot hold; a
calibration score rounded into a narrower type could otherwise fall below the threshold that
`keep` then compares it with.

*Proof.* $`n \hat R_n(\lambda) = \sum_i \frac{1}{m_i} \#\lbrace j : y_{ij} = 1, s_{ij} \gt \lambda \rbrace = \sum_m C_m(\lambda)/m`$, and
the equivalence multiplies by $`n + 1 \gt 0`$. By Proposition 12(b) the infimum is attained at 0 or at
a score of a disliked candidate, and the candidate set contains all of them and 1. The exact
condition is monotone in $`\lambda`$. The code locates the first candidate that meets the condition
with a float pass and then tests that candidate and its predecessor exactly; by monotonicity the
two tests prove that it is the first. When either test fails, a binary search with the exact
test replaces the float result. $`\blacksquare`$

A floating-point test alone is insufficient. With one user, three disliked candidates and
$`\varepsilon = \mathrm{fl}(2/3) \lt 2/3`$, keeping one disliked candidate gives
$`\frac{1}{2} \cdot \frac{1}{3} + \frac{1}{2} = 2/3 \gt \varepsilon`$, yet the float test accepts
it. Over 812 targets placed at such boundaries, a float test of the condition chose a smaller
threshold than the exact one in 307 cases, which keeps more candidates than the guarantee allows,
and a larger one in 11
([`tailsvm/scripts/rounding_study.py`](../tailsvm/scripts/rounding_study.py)). The exact test
returns the enumerated threshold in every case (`tailsvm/python/tests/test_regressions.py`), and
twelve such cases are shared test vectors for Rust and Julia, whose implementations make the same
exact comparison.

The lower bound of Proposition 9(d) is a real number that a float can only approximate. The function
`risk_floor` forms $`\min\lbrace R_0, \varepsilon - 2/(n+1) \rbrace`$ exactly, for the float values
of $`R_0`$ and $`\varepsilon`$ and any integer $`n`$, and rounds it once to the nearest float, which
can lie above the exact value by half a unit in the last place. In its certified mode it returns the
largest float not above the exact value, so the returned number is itself a lower bound.

**Proposition 21 (an exact certificate for the CVaR-SVM).** Let $`\Lambda`$ be the feasible set of
(D). For every $`(w, b)`$ and every $`\lambda \in \Lambda`$,

```math
\mathrm{D}(\lambda) \le \min J \le J(w, b)
\qquad\text{and}\qquad
\frac{1}{2} \lVert w - w^{\star} \rVert^2 \le J(w, b) - \min J \le J(w, b) - \mathrm{D}(\lambda) .
```

The repair of Remark 18 maps any finite $`\lambda \in \mathbb{R}^n`$ into $`\Lambda`$. So
$`J(w, b) - \mathrm{D}(\tilde\lambda)`$, evaluated exactly at the repaired multipliers, bounds the
suboptimality of $`(w, b)`$, and $`\sqrt{2 (J(w, b) - \mathrm{D}(\tilde\lambda))}`$ bounds
$`\lVert w - w^{\star} \rVert`$, independently of the solver's reported convergence status, for
every finite $`(w, b)`$ and $`\lambda`$. The certificate bounds the error of the weight vector but
does not establish an error bound for $`b`$ or $`\rho`$, which need not be unique (Proposition 15).
Code: `CVaRSVM.certify` and `tailsvm.cvar_svm.certify_exact`, which read every float input at its
exact rational value, evaluate $`J`$, the repair and $`\mathrm{D}`$ in rational arithmetic, and
round the square root upwards.

*Proof.* The first chain is weak duality for (P), whose optimal value is $`\min J`$ by Lemma 13.
For the second, write $`J(w, b) = \frac{1}{2} \lVert w \rVert^2 + h(w, b)`$ with $`h`$ convex. At a minimiser
$`(w^{\star}, b^{\star})`$, which exists by Proposition 15, the sum rule gives a subgradient $`g`$ of $`h`$
with $`(w^{\star}, 0) + g = 0`$. Then

```math
J(w, b) - J(w^{\star}, b^{\star}) \ge \tfrac{1}{2} \lVert w \rVert^2 - \tfrac{1}{2} \lVert w^{\star} \rVert^2 - \langle w^{\star}, w - w^{\star} \rangle = \tfrac{1}{2} \lVert w - w^{\star} \rVert^2 ,
```

the strong convexity of $`J`$ in $`w`$ ([Nesterov 2018](https://doi.org/10.1007/978-3-319-91578-4)). The repair clips to the box,
scales the larger class down so that $`\sum_i \lambda_i y_i = 0`$, which keeps the box, and scales all
multipliers down if their sum exceeds $`C`$, which keeps both. $`\blacksquare`$

The tests feed the certificate perturbed weights, multipliers that are random, negative, zero or
of size $`10^6`$, and a forged fit whose weights are off by 20%. Each time the exact lower bound
stays below every exact upper bound, the proved gap covers the true suboptimality, the weight
radius covers the distance to the best fit found, and the forged fit is not certified
(`tailsvm/python/tests/test_certificate.py`).

**Proposition 22 (rounding error of the other summaries).** In the setting of Theorem 19, with
$`4Ku \lt 1`$, $`V = \max(\lvert v_1 \rvert, \lvert v_K \rvert)`$ and $`D = v_K - v_1`$, the
computed mean, the computed $`\Pr(X \le t)`$ and the computed Wasserstein-1 distance between two
accepted rows on the same levels satisfy

```math
\lvert \hat m - \mathbb{E}[p^{\star}] \rvert \le \gamma_{2K+1} V + K\eta(V + 1), \qquad
\lvert \hat P - \Pr\nolimits_{p^{\star}}(X \le t) \rvert \le \gamma_{2K} + K\eta,
```

```math
\lvert \hat W - W_1(p^{\star}, q^{\star}) \rvert \le 3\gamma_{4K} D + 3K\eta D + K\eta .
```

*Proof.* By step (i) of Theorem 19, $`p_j = p^{\star}_j (1 + \phi_j) + e_j`$ with $`\lvert \phi_j \rvert \le \gamma_K`$ and
$`\lvert e_j \rvert \le \eta/2`$. For the mean, each product is $`\mathrm{fl}(p_j v_j) = p_j v_j (1 + \delta_j) + e'_j`$ with
$`\lvert \delta_j \rvert \le u`$ and $`\lvert e'_j \rvert \le \eta/2`$, and a sum of $`K`$ terms added left to right is within
$`\gamma_{K-1}`$ times the sum of their absolute values of the exact sum of the terms. Since
$`\sum_j p^{\star}_j \lvert v_j \rvert \le V`$, collecting the relative factors with
$`(1 + \gamma_a)(1 + \gamma_b) \le 1 + \gamma_{a+b}`$ gives $`\gamma_{2K+1} V`$, and the absolute terms add at most $`K\eta V`$
from the $`e_j`$ and $`K\eta`$ from the $`e'_j`$ and the sum. The probability is a sum of at most $`K`$
non-negative $`p_j`$, so its error is at most $`\gamma_K + \gamma_{K-1}(1 + \gamma_K) \le \gamma_{2K}`$ times
$`\Pr_{p^{\star}}(X \le t) \le 1`$, plus $`K\eta`$. For the distance, step (ii) of Theorem 19 gives
$`\hat F_j = F^{\star}_j (1 + \theta_j) + \epsilon_j`$ with $`\lvert \theta_j \rvert \le \gamma_{2K-2}`$ and $`\lvert \epsilon_j \rvert \le K\eta`$ for each row, so
the computed $`\lvert \hat F^P_j - \hat F^Q_j \rvert`$ is within $`3\gamma_{2K} + 3K\eta`$ of $`\lvert F^{P\star}_j - F^{Q\star}_j \rvert \le 1`$.
Each term $`(v_{j+1} - v_j) \lvert \cdot \rvert`$ adds two relative roundings and at most $`\eta/2`$, the sum of
$`K - 1`$ non-negative terms adds $`\gamma_{K-2}`$, and the gaps sum to $`D`$. Collecting terms,
$`3\gamma_{2K} + \gamma_2 + \gamma_{K-2} \le 3\gamma_{4K}`$ multiplies $`D`$, and the absolute terms come to at most
$`3K\eta D + K\eta`$. Projecting each result onto its exact range, which contains the exact value,
does not increase the error. $`\blacksquare`$

The bounds separate rounding from conditioning: they hold for every accepted input, and
$`\hat m`$, like $`\hat c`$, can lose all relative accuracy when $`V`$ is far larger than the mean, which is
then the conditioning of the problem, not a defect of the computation; `lower_cvar(...,
exact=True)` gives a correctly rounded CVaR in that case. The oracle
([`test_oracle.py`](../tailsvm/python/tests/test_oracle.py)) checks Theorem 19 and this
proposition against exact rational values over levels from $`10^{-323}`$ to $`10^{300}`$ and $`\alpha`$ down to
the smallest float; the largest errors found were about 40% of the bounds for the mean and the
probability and about 30% for the distance.

## 12. Theoretical contributions and relationship to prior work

The table identifies which results are known, which adapt a known result, and which are derived in
this work, with the closest prior work for each. "Derived in this work" means that the proof is
given here and that we did not find the statement in the work we cite. Several results are derived
from established theoretical foundations and adapted to the present setting; for each of them the
table names the foundation.

| result | status | closest prior work |
| --- | --- | --- |
| Theorem 1 | known; written for discrete ratings | [Rockafellar and Uryasev 2000](https://doi.org/10.21314/JOR.2000.038), [Acerbi and Tasche 2002](https://doi.org/10.1016/S0378-4266(02)00283-2) |
| Theorem 2 | known bound; the tightness example is derived in this work | [Prashanth and Bhat](https://arxiv.org/abs/1902.10709), Section 3 |
| Corollary 3 | derived in this work as a consequence of Theorem 2 | Theorem 2 |
| Proposition 4 | derived in this work from the definition; equivalent to the known fact that the CVaR bounds the quantile | [Rockafellar and Uryasev 2000](https://doi.org/10.21314/JOR.2000.038) |
| Remark 5 | known | [Bartlett, Jordan and McAuliffe 2006](https://doi.org/10.1198/016214505000000907) |
| Proposition 6 | known | [Chernozhukov, Fernández-Val and Galichon 2009](https://doi.org/10.1093/biomet/asp030) |
| Theorem 7 | known | [Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), Theorem 1 |
| Proposition 8 | derived in this work as a consequence of first-order dominance | Proposition 11(c) |
| Proposition 9(a), (b) | the identity for a sample mean under unequal inclusion probabilities, written for this loss; the uniform sufficient condition is derived in this work | [Schnabel et al. 2016](https://proceedings.mlr.press/v48/schnabel16.html), Section 3, on the bias of the naive estimator |
| Proposition 9(c) | adaptation | [Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), Section 4.1, and [Tibshirani et al. 2019](https://papers.nips.cc/paper/8522-conformal-prediction-under-covariate-shift) on risk control and conformal prediction under shift |
| Proposition 9(d) | adaptation; the boundary term is derived in this work | [Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), Theorem 2 |
| Proposition 10 | known | [Robertson 1977](https://doi.org/10.1108/eb026647), the probability ranking principle |
| Proposition 11 | known except (d), which is elementary | [Artzner et al. 1999](https://doi.org/10.1111/1467-9965.00068), [Acerbi and Tasche 2002](https://doi.org/10.1016/S0378-4266(02)00283-2) |
| Proposition 12 | derived in this work from the definitions | [Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) |
| Lemma 13, Theorem 14 | standard derivation for this problem | [Schölkopf et al. 2000](https://doi.org/10.1162/089976600300015565) for the $`\nu`$-SVM |
| Proposition 15 | adaptation of the $`\nu`$-property | [Schölkopf et al. 2000](https://doi.org/10.1162/089976600300015565), Proposition 5 |
| Proposition 16 | adaptation | [Crisp and Burges 1999](https://papers.nips.cc/paper/1687-a-geometric-interpretation-of-v-svm-classifiers), [Chang and Lin 2001](https://doi.org/10.1162/089976601750399335) |
| Theorem 17 | adaptation for the hinge loss | [Takeda and Sugiyama 2008](https://doi.org/10.1145/1390156.1390289) |
| Remark 18 | standard | [Chang and Lin 2001](https://doi.org/10.1162/089976601750399335) |
| Theorem 19 | derived in this work by a standard forward error analysis of this kernel | [Higham 2002](https://doi.org/10.1137/1.9780898718027), Chapters 2 to 4 |
| Corollary of Theorem 19 | derived in this work from the triangle inequality | Theorem 19 |
| Proposition 20 | the exact decision is derived in this work; that the guarantee holds for any fixed score is immediate | [Angelopoulos et al. 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), Theorem 1 |
| Proposition 21 | known: weak duality and strong convexity; the exact evaluation and the repair are derived in this work | [Nesterov 2018](https://doi.org/10.1007/978-3-319-91578-4) |
| Proposition 22 | standard forward error analysis of sums and products, applied here | [Higham 2002](https://doi.org/10.1137/1.9780898718027) |

## References

### Risk measures and rearrangement

Acerbi, C. and Tasche, D. (2002). [On the coherence of expected shortfall](https://doi.org/10.1016/S0378-4266(02)00283-2). *Journal of Banking and Finance* 26(7), 1487-1503.

Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). [Coherent measures of risk](https://doi.org/10.1111/1467-9965.00068). *Mathematical Finance* 9(3), 203-228.

Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2009). [Improving point and interval estimators of monotone functions by rearrangement](https://doi.org/10.1093/biomet/asp030). *Biometrika* 96(3), 559-575. Preprint [arXiv:0806.4730](https://arxiv.org/abs/0806.4730).

Prashanth, L. A. and Bhat, S. P. [A Wasserstein distance approach for concentration of empirical risk estimates](https://arxiv.org/abs/1902.10709). Preprint arXiv:1902.10709.

Rockafellar, R. T. and Uryasev, S. (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *Journal of Risk* 2(3), 21-41.

### Numerical analysis and optimisation

Higham, N. J. (2002). [*Accuracy and Stability of Numerical Algorithms*](https://doi.org/10.1137/1.9780898718027), 2nd edition. SIAM.

IEEE (2019). [*IEEE Standard for Floating-Point Arithmetic*](https://standards.ieee.org/standard/754-2019/), IEEE Std 754-2019.

Nesterov, Y. (2018). [*Lectures on Convex Optimization*](https://doi.org/10.1007/978-3-319-91578-4). Springer Optimization and Its Applications 137.

### Ordinal models, support vector machines and calibration

Bartlett, P. L., Jordan, M. I. and McAuliffe, J. D. (2006). [Convexity, classification, and risk bounds](https://doi.org/10.1198/016214505000000907). *Journal of the American Statistical Association* 101(473), 138-156.

Chang, C.-C. and Lin, C.-J. (2001). [Training ν-support vector classifiers: theory and algorithms](https://doi.org/10.1162/089976601750399335). *Neural Computation* 13, 2119-2147.

Chu, W. and Keerthi, S. S. (2007). [Support vector ordinal regression](https://doi.org/10.1162/neco.2007.19.3.792). *Neural Computation* 19(3), 792-815.

Crisp, D. J. and Burges, C. J. C. (1999). [A geometric interpretation of ν-SVM classifiers](https://papers.nips.cc/paper/1687-a-geometric-interpretation-of-v-svm-classifiers). *Advances in Neural Information Processing Systems 12*.

Frank, E. and Hall, M. (2001). [A simple approach to ordinal classification](https://doi.org/10.1007/3-540-44795-4_13). *ECML 2001*, 145-156.

Platt, J. C. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In Smola, Bartlett, Schölkopf and Schuurmans (eds.), [*Advances in Large Margin Classifiers*](https://ei.is.mpg.de/publications/974), MIT Press.

Schölkopf, B., Smola, A. J., Williamson, R. C. and Bartlett, P. L. (2000). [New support vector algorithms](https://doi.org/10.1162/089976600300015565). *Neural Computation* 12(5), 1207-1245.

Takeda, A. and Sugiyama, M. (2008). [ν-support vector machine as conditional value-at-risk minimization](https://doi.org/10.1145/1390156.1390289). *ICML 2008*, 1056-1063.

### Conformal risk control

Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2025). [Learn then test: calibrating predictive algorithms to achieve risk control](https://doi.org/10.1214/24-AOAS1998). *Annals of Applied Statistics* 19(2), 1641-1662. Preprint [arXiv:2110.01052](https://arxiv.org/abs/2110.01052).

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). *ICLR 2024*. Preprint [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).

Tibshirani, R. J., Barber, R. F., Candès, E. J. and Ramdas, A. (2019). [Conformal prediction under covariate shift](https://papers.nips.cc/paper/8522-conformal-prediction-under-covariate-shift). *Advances in Neural Information Processing Systems 32*.

### Missing data in recommendation

Marlin, B. M. and Zemel, R. S. (2009). [Collaborative prediction and ranking with non-random missing data](https://doi.org/10.1145/1639714.1639717). *RecSys 2009*.

Schnabel, T., Swaminathan, A., Singh, A., Chandak, N. and Joachims, T. (2016). [Recommendations as treatments: debiasing learning and evaluation](https://proceedings.mlr.press/v48/schnabel16.html). *ICML 2016*.

### Ranking

Robertson, S. E. (1977). [The probability ranking principle in IR](https://doi.org/10.1108/eb026647). *Journal of Documentation* 33(4), 294-304.

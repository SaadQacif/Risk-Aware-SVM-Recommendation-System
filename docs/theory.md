# Theory

This note states and proves the results that the experiments rely on. Each statement names the
code that implements it, and each is also checked numerically in [`tests/test_theory.py`](../tests/test_theory.py).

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

Form (A) is the one computed in code (`rasvm.risk.lower_cvar`, and `lower_cvar_exact` in
rational arithmetic); (B) gives the Lipschitz bound of Section 2 and (C) is the variational form
of [Rockafellar and Uryasev (2000)](https://doi.org/10.21314/JOR.2000.038).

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

## 2. How estimation error moves CVaR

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

**Corollary 3 (when a CVaR ranking is reliable).** If every item's prediction satisfies
$`W_1(P_i, Q_i) \le e`$ and $`\mathrm{CVaR}_\alpha(P_i) - \mathrm{CVaR}_\alpha(P_j) \gt 2e/\alpha`$,
the predicted CVaRs order $`i`$ and $`j`$ correctly. For the mean ($`\alpha = 1`$) a gap of $`2e`$
suffices.

*Proof.* By Theorem 2 each predicted CVaR is within $`e/\alpha`$ of the true one. $`\blacksquare`$

For a given distribution error, the gap that guarantees the CVaR order is therefore $`1/\alpha`$
times the gap that guarantees the mean order. This is a sufficient condition: two items can be
ordered correctly with a smaller gap. A small $`\alpha`$ targets the bad tail more sharply but amplifies estimation
error, which is why $`\alpha`$ is chosen on validation data from a fixed grid.

**Proposition 4 (CVaR controls the chance of a dislike).** For any threshold $`t`$, if
$`\mathrm{CVaR}_\alpha(X) \gt t`$ then $`\Pr(X \le t) \lt \alpha`$.

*Proof.* If $`\Pr(X \le t) \ge \alpha`$, then $`F^{-1}(s) \le t`$ for all $`s \in (0, \alpha]`$, and
the definition gives $`\mathrm{CVaR}_\alpha(X) \le t`$. $`\blacksquare`$

With Theorem 2: if $`W_1(P, Q) \le e`$ and $`\mathrm{CVaR}_\alpha(Q) \gt t + e/\alpha`$, then the
true dislike probability $`\Pr(X \le t)`$ is below $`\alpha`$. A top-$`k`$ list built from such
items has an expected share of dislikes below $`\alpha`$. The bound is only as good as $`e`$,
which real data cannot reveal; the synthetic study measures it where the truth is known.

## 3. Turning threshold SVMs into a distribution

The [Frank-Hall](https://doi.org/10.1007/3-540-44795-4_13) decomposition fits one binary classifier per threshold for
$`G_t(x) = \Pr(X \gt v_t \mid x)`$, $`t = 1, \dots, K-1`$. Two facts matter.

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

**Proposition 6 (rearrangement never hurts).** The true $`G_t`$ is non-increasing in $`t`$, but
independently fitted estimates $`\hat G_t`$ can cross. Let $`\hat G^{\star}`$ be $`\hat G`$ sorted in
non-increasing order. For every convex $`\varphi`$,

```math
\sum_{t=1}^{K-1} \varphi\bigl(\hat G^{\star}_t - G_t\bigr) \le \sum_{t=1}^{K-1} \varphi\bigl(\hat G_t - G_t\bigr),
```

so in particular the squared and absolute errors summed over thresholds do not increase
([Chernozhukov, Fernández-Val and Galichon 2009](https://doi.org/10.1093/biomet/asp030) prove the continuous version). The statement is
about such sums only: it says nothing about each threshold separately, or about the log loss of
the distribution built from $`\hat G^{\star}`$, which are measured, not guaranteed. Code:
`rasvm.models.svm.rearrange`.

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

## 4. A finite-sample guarantee: conformal risk control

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

## 5. When risk-aware ranking can differ from mean ranking

**Proposition 8 (single-index models cannot rank by risk).** Suppose every item's predictive
distribution has the form

```math
F_i(v_j) = \Psi\left(\frac{\theta_j - m_i}{s}\right), \qquad j = 1, \dots, K-1,
```

with one strictly increasing $`\Psi`$, one set of thresholds $`\theta`$ and one scale $`s \gt 0`$
shared by all items. If $`m_i \gt m_k`$, then $`\mathbb{E}[X_i] \gt \mathbb{E}[X_k]`$, and
$`\mathrm{CVaR}_\alpha(X_i) \ge \mathrm{CVaR}_\alpha(X_k)`$ and $`\Pr(X_i \le t) \le \Pr(X_k \le t)`$
for every $`\alpha`$ and $`t`$. The code ranks by CVaR and breaks exact ties by the mean
(lexicographic order), so in such a family CVaR ranking is exactly mean ranking. Code:
`rasvm.rankers.score`, `rasvm.synthetic.fit_world`.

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

The condition is on the family of distributions, not on the number of scores: a model with one
score per pair can still produce distributions whose shape changes with the score, and then
CVaR ranking can differ from mean ranking.

The ordinal logit (one index $`w^{\top} x`$), SVOR (one learned score) and the Gaussian MF model
(fixed $`\sigma`$, so $`F_j = \Phi((c_j - m)/\sigma)`$) all have this form. For them, risk-aware
ranking returns the mean ranking whatever $`\alpha`$ or the penalty weight is, so they cannot test
hypothesis H2 at all. A model can rank by risk only if the shape of its distributions changes
across items in a way that a shift cannot express. The Frank-Hall SVM fits a separate weight vector per threshold, which is why it is
the model of H2. By the same argument, a world in which the truth is a single-index family gives
risk-aware ranking nothing to find, which is why the synthetic study also uses a world with one
scale per item.

## 6. When the observed loss stands for the catalogue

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

The jump condition holds when the predicted dislike probabilities of the disliked candidates are
almost surely distinct across all users and items, since $`L_i`$ then jumps by $`1/m_i \le 1`$ at
a time. Code: [`experiments/crc_synthetic.py`](../experiments/crc_synthetic.py), [`experiments/selection_condition.py`](../experiments/selection_condition.py); checked in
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

Part (a) holds when ratings are missing at random: the observed set is then a uniform sample of
all items whatever the ratings, and by symmetry the held-out part is uniform on the rest. Under
self-selection it fails, and (b) says which way the observed loss errs. When the chance of
rating an item grows with its rating and does not separate the two disliked levels, every
disliked item is under-sampled, (c) gives $`\mathbb{E}[T_{n+1}(\hat\lambda)] \ge \mathbb{E}[L_{n+1}(\hat\lambda)]`$,
and (d) bounds the latter from below: the guarantee then gives no upper bound on the catalogue
risk, and the catalogue risk is at least about $`\varepsilon`$ unless recommending everything
already has an observed loss below the target. The boundary term cannot be dropped. If no
candidate is ever disliked, every loss is 0, $`\hat\lambda = 0`$ and
$`\mathbb{E}[L_{n+1}(\hat\lambda)] = 0`$, which is below $`\varepsilon - 2/(n+1)`$ once
$`n + 1 \gt 2/\varepsilon`$.

When the choice of items depends on their covariates rather than on their ratings, no sign
follows: if users pick items with a low dislike probability and the ratings are then drawn from
those probabilities, (b) can be positive or negative depending on $`\lambda`$
([`tests/test_coat.py`](../tests/test_coat.py), `test_analysis_on_known_probabilities`, where the rule is conservative at
$`\varepsilon = 0.05`$ and exceeds $`\varepsilon = 0.15`$). In the synthetic world, selection
weights include item popularity, so the uniform condition at the end of (b) holds for almost no
user at $`\gamma \le 1`$, while the condition at $`\lambda = 0`$ holds for every user
([`results/selection_condition.md`](../results/selection_condition.md)). Self-selection also makes the ratings that were never
observed lean low, so the realised risk $`T_i`$ exceeds the fresh risk, the same sum with
$`\Pr(r_{ij} \le 2)`$ in place of the indicator, which is what a newly drawn rating would give.
The synthetic study reports all three quantities.

## 7. The best list for the expected number of dislikes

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

## References

### Risk measures and rearrangement

Rockafellar, R. T. and Uryasev, S. (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *Journal of Risk* 2(3), 21-41.

Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2009). [Improving point and interval estimators of monotone functions by rearrangement](https://doi.org/10.1093/biomet/asp030). *Biometrika* 96(3), 559-575. Preprint [arXiv:0806.4730](https://arxiv.org/abs/0806.4730).

### Ordinal models, support vector machines and calibration

Bartlett, P. L., Jordan, M. I. and McAuliffe, J. D. (2006). [Convexity, classification, and risk bounds](https://doi.org/10.1198/016214505000000907). *Journal of the American Statistical Association* 101(473), 138-156.

Chu, W. and Keerthi, S. S. (2007). [Support vector ordinal regression](https://doi.org/10.1162/neco.2007.19.3.792). *Neural Computation* 19(3), 792-815.

Frank, E. and Hall, M. (2001). [A simple approach to ordinal classification](https://doi.org/10.1007/3-540-44795-4_13). *ECML 2001*, 145-156.

Platt, J. C. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In Smola, Bartlett, Schölkopf and Schuurmans (eds.), [*Advances in Large Margin Classifiers*](https://ei.is.mpg.de/publications/974), MIT Press.

### Conformal risk control

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). *ICLR 2024*. Preprint [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).

Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2025). [Learn then test: calibrating predictive algorithms to achieve risk control](https://doi.org/10.1214/24-AOAS1998). *Annals of Applied Statistics* 19(2), 1641-1662. Preprint [arXiv:2110.01052](https://arxiv.org/abs/2110.01052).

### Missing data in recommendation

Marlin, B. M. and Zemel, R. S. (2009). [Collaborative prediction and ranking with non-random missing data](https://doi.org/10.1145/1639714.1639717). *RecSys 2009*.

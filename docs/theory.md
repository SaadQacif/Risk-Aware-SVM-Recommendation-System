# Theory

This note states and proves the results that the experiments rely on. Each statement names the
code that implements it, and each is also checked numerically in `tests/test_theory.py`.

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

**Theorem 1 (four equal forms).** For every $`\alpha \in (0, 1]`$ the following four expressions
are equal.

```math
\begin{aligned}
\text{(A)} \quad & \mathrm{CVaR}_\alpha = \frac{1}{\alpha} \sum_{j=1}^{K} v_j \, \min\bigl(p_j, (\alpha - F_{j-1})^{+}\bigr) \\
\text{(B)} \quad & \mathrm{CVaR}_\alpha = \frac{1}{\alpha} \int_0^\alpha F^{-1}(t) \, dt \\
\text{(C)} \quad & \mathrm{CVaR}_\alpha = \max_{c \in \mathbb{R}} \Bigl\lbrace c - \frac{1}{\alpha} \mathbb{E}\bigl[(c - X)^{+}\bigr] \Bigr\rbrace, \quad \text{attained at } c^{\star} = F^{-1}(\alpha) \\
\text{(D)} \quad & \mathrm{CVaR}_\alpha = v_K - \frac{1}{\alpha} \int_{v_1}^{v_K} \min\bigl(F(x), \alpha\bigr) \, dx
\end{aligned}
```

Form (A) is the one computed in code (`rasvm.risk.lower_cvar`, and `lower_cvar_exact` in
rational arithmetic).

*Proof.* (A) equals (B). On $`(F_{j-1}, F_j]`$ the quantile function equals $`v_j`$, so the integral
over $`(0, \alpha]`$ is the sum of $`v_j`$ times the length of $`(F_{j-1}, F_j] \cap (0, \alpha]`$,
which is $`(\min(F_j, \alpha) - F_{j-1})^{+} = \min(p_j, (\alpha - F_{j-1})^{+})`$.

(B) equals (D). For $`t \in (0, 1]`$ and $`x \in [v_1, v_K]`$ we have $`F(x) \ge t`$ if and only if
$`x \ge F^{-1}(t)`$, because $`F`$ is a right-continuous step function. Hence

```math
F^{-1}(t) = v_1 + \int_{v_1}^{v_K} \mathbf{1}\lbrace F(x) \lt t \rbrace \, dx .
```

Integrating over $`t \in (0, \alpha]`$ and exchanging the order of integration (Tonelli),

```math
\int_0^\alpha F^{-1}(t) \, dt
= \alpha v_1 + \int_{v_1}^{v_K} \bigl(\alpha - \min(F(x), \alpha)\bigr) \, dx
= \alpha v_K - \int_{v_1}^{v_K} \min(F(x), \alpha) \, dx .
```

(D) equals (C). For any $`c`$, $`\mathbb{E}[(c - X)^{+}] = \int_{-\infty}^{c} F(x) \, dx`$, so the
objective in (C) is $`g(c) = c - \frac{1}{\alpha} \int_{v_1}^{c} F(x) \, dx`$ for $`c \ge v_1`$.
Split the integral in (D) at $`c^{\star}`$: below $`c^{\star}`$ we have $`F \lt \alpha`$ and
$`\min(F, \alpha) = F`$, and from $`c^{\star}`$ on $`F \ge \alpha`$ and $`\min(F, \alpha) = \alpha`$.
So (D) equals $`v_K - \frac{1}{\alpha} \int_{v_1}^{c^{\star}} F \, dx - (v_K - c^{\star}) = g(c^{\star})`$.
For any $`c \in [v_1, v_K]`$,

```math
\text{(D)} - g(c) = \frac{1}{\alpha} \left[ \int_{c}^{v_K} \bigl(\alpha - \min(F, \alpha)\bigr) \, dx + \int_{v_1}^{c} \bigl(F - \min(F, \alpha)\bigr) \, dx \right] \ge 0 .
```

For $`c \lt v_1`$, $`g(c) = c \lt v_1 \le \text{(D)}`$. For $`c \gt v_K`$,
$`g(c) = c (1 - 1/\alpha) + \mathbb{E}[X]/\alpha`$ is non-increasing in $`c`$, so
$`g(c) \le g(v_K) \le \text{(D)}`$. Hence (D) is the maximum of $`g`$, attained at $`c^{\star}`$. $`\blacksquare`$

Several consequences are used later. $`\mathrm{CVaR}_1 = \mathbb{E}[X]`$, $`\mathrm{CVaR}_\alpha`$ is
non-decreasing in $`\alpha`$, and as $`\alpha \to 0`$ it tends to the smallest level with positive
probability. It is translation-equivariant and positively homogeneous, and by (C) it is a maximum
of functions affine in the distribution, hence convex under mixtures of distributions.

## 2. How estimation error moves CVaR

Let $`P`$ and $`Q`$ be two distributions on $`[v_1, v_K]`$ with distribution functions $`F_P`$ and $`F_Q`$,
and let

```math
W_1(P, Q) = \int \lvert F_P(x) - F_Q(x) \rvert \, dx = \sum_{j=1}^{K-1} \lvert F_P(v_j) - F_Q(v_j) \rvert \, (v_{j+1} - v_j)
```

be the Wasserstein-1 distance (code: `rasvm.risk.wasserstein1`).

**Theorem 2 (CVaR is $`1/\alpha`$-Lipschitz in $`W_1`$).** For all such $`P`$ and $`Q`$,

```math
\bigl\lvert \mathrm{CVaR}_\alpha(P) - \mathrm{CVaR}_\alpha(Q) \bigr\rvert \le \frac{W_1(P, Q)}{\alpha},
```

and the constant $`1/\alpha`$ cannot be improved.

*Proof.* Subtract the two copies of form (D) and use
$`\lvert \min(s, \alpha) - \min(u, \alpha) \rvert \le \lvert s - u \rvert`$. For tightness, let
$`P`$ put mass $`\alpha`$ at a level $`x`$ and the rest at $`v_K`$, and let $`Q`$ put mass $`\alpha`$ at
$`x + d`$ and the rest at $`v_K`$. Then $`\mathrm{CVaR}_\alpha(P) = x`$,
$`\mathrm{CVaR}_\alpha(Q) = x + d`$ and $`W_1(P, Q) = \alpha d`$. $`\blacksquare`$

Since $`W_1 \le (v_K - v_1) \sup_x \lvert F_P(x) - F_Q(x) \rvert`$, a model whose predicted
distribution function is off by at most $`e`$ everywhere has CVaR error at most
$`(v_K - v_1) e / \alpha`$, which is $`4e/\alpha`$ on MovieLens.

**Corollary 3 (when a CVaR ranking is reliable).** Suppose every item's predicted distribution
$`Q_i`$ satisfies $`W_1(P_i, Q_i) \le e`$. If
$`\mathrm{CVaR}_\alpha(P_i) - \mathrm{CVaR}_\alpha(P_j) \gt 2e/\alpha`$, the predicted CVaRs order
$`i`$ and $`j`$ correctly. For the mean ($`\alpha = 1`$) a gap of $`2e`$ suffices.

Ranking by CVaR therefore asks for distribution estimates $`\alpha`$ times more accurate than
ranking by the mean. A small $`\alpha`$ targets the bad tail more sharply but amplifies estimation
error by $`1/\alpha`$, which is why $`\alpha`$ is chosen on validation data from a fixed grid rather
than set small by hand.

**Proposition 4 (CVaR controls the chance of a dislike).** For any threshold $`t`$, if
$`\mathrm{CVaR}_\alpha(X) \gt t`$ then $`\Pr(X \le t) \lt \alpha`$.

*Proof.* If $`\Pr(X \le t) \ge \alpha`$, then $`F^{-1}(s) \le t`$ for every $`s \in (0, \alpha]`$, so
by (B) $`\mathrm{CVaR}_\alpha(X) \le t`$. $`\blacksquare`$

Combined with Theorem 2, this says that if a predicted distribution $`Q`$ is within $`W_1 = e`$ of
the truth and $`\mathrm{CVaR}_\alpha(Q) \gt t + e/\alpha`$, then the true dislike probability
$`\Pr(X \le t)`$ is below $`\alpha`$. With $`t = 2`$ on MovieLens, every item in a top-$`k`$ list chosen
this way has true dislike probability below $`\alpha`$, so the expected share of disliked items in
the list is below $`\alpha`$. The guarantee is only as good as $`e`$, which cannot be observed on
real data; the synthetic study measures it where the truth is known.

## 3. Turning threshold SVMs into a distribution

The Frank-Hall decomposition fits one binary classifier per threshold for
$`G_t(x) = \Pr(X \gt v_t \mid x)`$, $`t = 1, \dots, K-1`$. Two facts matter.

**Remark 5 (an SVM score is not a probability).** The hinge loss is classification-calibrated
(Bartlett, Jordan and McAuliffe 2006): its minimiser has the sign of $`2 G_t(x) - 1`$, but its size
carries no probability. A monotone map from score to probability has to be fitted separately. We
fit Platt's sigmoid (Platt 1999) on decision values of data the SVM did not see, by $`K`$-fold
cross-fitting within the training data, because in-sample decision values are systematically
too confident.

**Proposition 6 (rearrangement never hurts).** The true $`G_t`$ is non-increasing in $`t`$, but
independently fitted estimates $`\hat G_t`$ can cross. Let $`\hat G^{\star}`$ be $`\hat G`$ sorted in
non-increasing order. For every convex $`\varphi`$,

```math
\sum_{t=1}^{K-1} \varphi\bigl(\hat G^{\star}_t - G_t\bigr) \le \sum_{t=1}^{K-1} \varphi\bigl(\hat G_t - G_t\bigr),
```

so in particular the squared and absolute errors do not increase (Chernozhukov, Fernandez-Val and
Galichon 2009 prove the continuous version). Code: `rasvm.models.svm.rearrange`.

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

The second SVM variant (SVOR, after Chu and Keerthi 2007) learns one score $`s(x) = w^{\top} x`$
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

**Theorem 7 (Angelopoulos, Bates, Fisch, Lei and Schuster 2024, Theorem 1).** Let
$`\hat R_n(\lambda) = \frac{1}{n} \sum_{i=1}^{n} L_i(\lambda)`$ and

```math
\hat\lambda = \inf \Bigl\lbrace \lambda : \frac{n}{n+1} \hat R_n(\lambda) + \frac{1}{n+1} \le \varepsilon \Bigr\rbrace .
```

Then $`\mathbb{E}\bigl[L_{n+1}(\hat\lambda)\bigr] \le \varepsilon`$, the expectation taken over
calibration and test users together. Code: `rasvm.conformal.risk_control`, which searches a grid
that ends at $`\lambda = 1`$; the infimum over a grid is at least the infimum over $`[0, 1]`$, so the
guarantee is kept.

Two conditions carry the whole guarantee, and each has a test bed in this project. The first is
exchangeability of users, which holds by design on Jester because users are split at random. The
second is that the loss must be observable: $`L_i`$ needs to know which recommended items the user
dislikes. On the Jester dense block, 99.9% of users rated all ten jokes, so the loss is observed;
users missing any of the ten are dropped before splitting, which keeps exchangeability. On
MovieLens only the items a user chose to rate are observed. The guarantee then holds for the
observed loss but says nothing about the dislike rate among items the user never rated, which is
what a recommender is exposed to when ratings are missing not at random (Marlin and Zemel 2009).
Section 6 makes this precise, and the synthetic study measures the gap with a known truth.

## 5. When risk-aware ranking can differ from mean ranking

**Proposition 8 (single-index models cannot rank by risk).** Suppose every item's predictive
distribution has the form

```math
F_i(v_j) = \Psi\left(\frac{\theta_j - m_i}{s}\right), \qquad j = 1, \dots, K-1,
```

with one strictly increasing $`\Psi`$, one set of thresholds $`\theta`$ and one scale $`s \gt 0`$
shared by all items. Then the mean, $`\mathrm{CVaR}_\alpha`$ for every $`\alpha`$, and
$`-\Pr(X \le t)`$ for every $`t`$ all order items by $`m_i`$. With the tie-break used in the code,
$`\mathrm{CVaR}_\alpha + 10^{-6} \, \mathbb{E}[X]`$, CVaR ranking is exactly mean ranking. Code:
`rasvm.rankers.score`, `rasvm.synthetic.fit_world`.

*Proof.* If $`m_i \gt m_k`$ then $`F_i(v_j) \lt F_k(v_j)`$ for every $`j \lt K`$, since $`\Psi`$ is
strictly increasing, so $`X_i`$ strictly dominates $`X_k`$ in first order. The mean is

```math
\mathbb{E}[X] = v_K - \sum_{j=1}^{K-1} (v_{j+1} - v_j) F_j ,
```

strictly decreasing in each $`F_j`$, so $`\mathbb{E}[X_i] \gt \mathbb{E}[X_k]`$. By form (D) of
Theorem 1,

```math
\mathrm{CVaR}_\alpha = v_K - \frac{1}{\alpha} \sum_{j=1}^{K-1} (v_{j+1} - v_j) \min(F_j, \alpha),
```

non-increasing in each $`F_j`$, so $`\mathrm{CVaR}_\alpha(X_i) \ge \mathrm{CVaR}_\alpha(X_k)`$, and
$`\Pr(X_i \le t) \le \Pr(X_k \le t)`$ directly. The tie-broken CVaR score is the sum of a weakly
and a strictly larger term, so it is strictly larger for $`X_i`$. $`\blacksquare`$

The ordinal logit (one index $`w^{\top} x`$), SVOR (one learned score) and the Gaussian MF model
(fixed $`\sigma`$, so $`F_j = \Phi((c_j - m)/\sigma)`$) all have this form. For them, risk-aware
ranking returns the mean ranking whatever $`\alpha`$ or the penalty weight is, so they cannot test
hypothesis H2 at all. A model can rank by risk only if the shape of its distributions changes
across items. The Frank-Hall SVM fits a separate weight vector per threshold, which is why it is
the model of H2. By the same argument, a world in which the truth is a single-index family gives
risk-aware ranking nothing to find, which is why the synthetic study also uses a world with one
scale per item.

## 6. When the observed loss stands for the catalogue

**Proposition 9.** Let user $`i`$'s unobserved catalogue be $`C_i`$, the items absent from their
training ratings, and let $`H_i \subseteq C_i`$ be their held-out rated items, with
$`m_i = \lvert H_i \rvert`$. For a rule that recommends $`\lbrace j : p_{ij} \lt 1 - \lambda \rbrace`$,
write the observed loss and the catalogue risk as

```math
L_i(\lambda) = \frac{1}{m_i} \sum_{j \in H_i} \mathbf{1}\lbrace p_{ij} \lt 1 - \lambda \rbrace \, \mathbf{1}\lbrace r_{ij} \le 2 \rbrace,
\qquad
T_i(\lambda) = \frac{1}{\lvert C_i \rvert} \sum_{j \in C_i} \mathbf{1}\lbrace p_{ij} \lt 1 - \lambda \rbrace \, \Pr(r_{ij} \le 2).
```

Suppose that, given all users' training ratings (and so given the fitted model), $`H_i`$ is a
uniformly random $`m_i`$-subset of $`C_i`$, independent of the ratings, and that ratings off the
training set are independent of it. Then
$`\mathbb{E}[L_i(\lambda) \mid \text{training data}] = \mathbb{E}[T_i(\lambda) \mid \text{training data}]`$
for every fixed $`\lambda`$, and the guarantee
$`\mathbb{E}[L_{n+1}(\hat\lambda)] \le \varepsilon`$ implies
$`\mathbb{E}[T_{n+1}(\hat\lambda)] \le \varepsilon`$. Code: `experiments/crc_synthetic.py`.

*Proof.* Each $`j \in C_i`$ lies in $`H_i`$ with probability $`m_i / \lvert C_i \rvert`$, so for any
fixed numbers $`a_j`$,

```math
\mathbb{E}\Bigl[\frac{1}{m_i} \sum_{j \in H_i} a_j\Bigr] = \frac{1}{\lvert C_i \rvert} \sum_{j \in C_i} a_j .
```

Ratings off the training set are independent of the draw, so taking the expectation over them
first replaces $`\mathbf{1}\lbrace r_{ij} \le 2 \rbrace`$ by $`\Pr(r_{ij} \le 2)`$; then apply the
identity with $`a_j = \mathbf{1}\lbrace p_{ij} \lt 1 - \lambda \rbrace \Pr(r_{ij} \le 2)`$. The rule
$`\hat\lambda`$ is a function of the calibration users' held-out data, which given the training
data is independent of the new user's held-out draw, so the identity also holds at
$`\lambda = \hat\lambda`$. $`\blacksquare`$

Uniform sampling of $`H_i`$ from $`C_i`$ holds when ratings are missing at random. The observed set is
then a uniform sample of all items and the held-out part a random subset of it, so by symmetry,
given the training part, the held-out part is uniform on the rest. Under self-selection, where
items are more likely to be rated when liked, it fails, $`\mathbb{E}[L_i] \lt \mathbb{E}[T_i]`$,
and the guarantee on the observed loss no longer bounds the catalogue risk.

## References

Angelopoulos, Bates, Fisch, Lei and Schuster. Conformal Risk Control. ICLR 2024.

Bartlett, Jordan and McAuliffe. Convexity, Classification, and Risk Bounds. JASA 2006.

Chernozhukov, Fernandez-Val and Galichon. Improving Point and Interval Estimators of Monotone
Functions by Rearrangement. Biometrika 2009.

Chu and Keerthi. Support Vector Ordinal Regression. Neural Computation 2007.

Frank and Hall. A Simple Approach to Ordinal Classification. ECML 2001.

Marlin and Zemel. Collaborative Prediction and Ranking with Non-Random Missing Data. RecSys 2009.

Platt. Probabilistic Outputs for Support Vector Machines. 1999.

Rockafellar and Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2000.

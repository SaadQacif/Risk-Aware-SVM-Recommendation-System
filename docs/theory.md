# Theory

Notation. A rating X takes values in levels v_1 < ... < v_K with probabilities p_1, ..., p_K and
distribution function F(x) = P(X <= x). Write F_j = F(v_j), F_0 = 0, and
F^{-1}(t) = min{v_j : F_j >= t} for t in (0, 1]. Higher ratings are better, so risk sits in the
lower tail. Throughout, a in (0, 1].

The code for each statement is named in brackets; each result is also checked numerically in
`tests/test_theory.py`.

## 1. Lower-tail CVaR of a discrete rating distribution

**Definition.** CVaR_a(X) = (1/a) * integral_0^a F^{-1}(t) dt, the mean of the worst a-fraction of
probability mass.

**Theorem 1 (four equal forms).** For every a in (0, 1],

    (A)  CVaR_a = (1/a) * sum_j v_j * min(p_j, (a - F_{j-1})^+)                    [risk.lower_cvar]
    (B)  CVaR_a = (1/a) * integral_0^a F^{-1}(t) dt
    (C)  CVaR_a = max_c { c - (1/a) E[(c - X)^+] }, attained at c* = F^{-1}(a)
    (D)  CVaR_a = v_K - (1/a) * integral_{v_1}^{v_K} min(F(x), a) dx

*Proof.* (A) = (B): F^{-1}(t) = v_j exactly for t in (F_{j-1}, F_j], so the integral over (0, a]
is the sum of v_j times the length of (F_{j-1}, F_j] intersected with (0, a], which is
(min(F_j, a) - F_{j-1})^+ = min(p_j, (a - F_{j-1})^+).

(B) = (D): for t in (0, 1] and x in [v_1, v_K], F(x) >= t if and only if x >= F^{-1}(t), because
F is a right-continuous step function. Hence F^{-1}(t) = v_1 + integral_{v_1}^{v_K} 1{F(x) < t} dx.
Integrating over t in (0, a] and exchanging the order (Tonelli),

    integral_0^a F^{-1}(t) dt = a v_1 + integral_{v_1}^{v_K} (a - min(F(x), a)) dx
                              = a v_K - integral_{v_1}^{v_K} min(F(x), a) dx.

(D) = (C): for any c, E[(c - X)^+] = integral_{-inf}^{c} F(x) dx, so
g(c) = c - (1/a) integral_{v_1}^{c} F(x) dx for c >= v_1. Split the integral in (D) at c*: below
c*, F < a and min(F, a) = F; from c* on, F >= a and min(F, a) = a. So (D) equals
v_K - (1/a) integral_{v_1}^{c*} F - (v_K - c*) = g(c*). For any c in [v_1, v_K],

    (D) - g(c) = (1/a) [ integral_c^{v_K} (a - min(F, a)) dx + integral_{v_1}^{c} (F - min(F, a)) dx ] >= 0.

For c < v_1, g(c) = c < v_1 <= (D). For c > v_K, g(c) = c (1 - 1/a) + E[X]/a is non-increasing
in c, so g(c) <= g(v_K) <= (D). Hence (D) is the maximum of g, attained at c*. QED

Consequences used later: CVaR_1 = E[X]; CVaR_a is non-decreasing in a; as a -> 0 it tends to the
smallest level with positive probability; it is translation-equivariant and positively
homogeneous; and by (C) it is a maximum of functions affine in the distribution, hence convex
under mixtures of distributions.

## 2. How estimation error moves CVaR

Let P and Q be two distributions on [v_1, v_K] with distribution functions F_P, F_Q, and let
W_1(P, Q) = integral |F_P(x) - F_Q(x)| dx be the Wasserstein-1 distance. On the levels,
W_1 = sum_{j<K} |F_P(v_j) - F_Q(v_j)| (v_{j+1} - v_j).                         [risk.wasserstein1]

**Theorem 2 (CVaR is (1/a)-Lipschitz in W_1).**

    |CVaR_a(P) - CVaR_a(Q)| <= W_1(P, Q) / a,

and the constant 1/a cannot be improved.

*Proof.* Subtract the two copies of form (D) and use |min(s, a) - min(u, a)| <= |s - u|.
Tightness: let P put mass a at a level x and the rest at v_K, and Q put mass a at x + d and the
rest at v_K. Then CVaR_a(P) = x, CVaR_a(Q) = x + d, and W_1(P, Q) = a d. QED

Since W_1 <= (v_K - v_1) sup_x |F_P - F_Q|, a model whose predicted distribution function is off by
at most e everywhere has CVaR error at most (v_K - v_1) e / a; for MovieLens, 4e/a.

**Corollary 3 (when a CVaR ranking is reliable).** Suppose every item's predicted distribution Q_i
satisfies W_1(P_i, Q_i) <= e. If CVaR_a(P_i) - CVaR_a(P_j) > 2e/a, the predicted CVaRs order i
and j correctly. For the mean (a = 1) a gap of 2e suffices.

So ranking by CVaR asks for distribution estimates a times more accurate than ranking by the mean.
This is the trade-off the experiments measure: a small a targets the bad tail more sharply but
amplifies estimation error by 1/a. It is the reason a is chosen on validation data from a fixed
grid rather than set small by hand.

**Proposition 4 (CVaR controls the chance of a dislike).** For any threshold t, if
CVaR_a(X) > t then P(X <= t) < a.

*Proof.* If P(X <= t) >= a, then F^{-1}(s) <= t for every s in (0, a], so by (B) CVaR_a <= t. QED

Combining with Theorem 2: if a predicted distribution Q is within W_1 = e of the truth and
CVaR_a(Q) > t + e/a, then the true dislike probability P(X <= t) is below a. With t = 2 on
MovieLens, every item in a top-k list chosen this way has true dislike probability below a, so
the expected share of disliked items in the list is below a. The guarantee is only as good as e,
and e is not observable on real data; the synthetic study (step 6) measures it where the truth is
known.

## 3. Turning threshold SVMs into a distribution

The Frank-Hall decomposition fits one binary classifier per threshold for P(X > v_t | x),
t = 1..K-1. Two facts matter.

**Remark 5 (an SVM score is not a probability).** The hinge loss is classification-calibrated
(Bartlett, Jordan and McAuliffe 2006): its minimiser has the sign of 2 P(X > v_t | x) - 1, but its
size carries no probability. A monotone map from score to probability has to be fitted
separately. We fit Platt's sigmoid (Platt 1999) on decision values of data the SVM did not see,
by K-fold cross-fitting within the training data, because in-sample decision values are
systematically too confident.

**Proposition 6 (rearrangement never hurts).** The true G_t = P(X > v_t | x) is non-increasing in
t, but independently fitted estimates H_t can cross. Let H* be H sorted in non-increasing order.
For every convex phi, sum_t phi(H*_t - G_t) <= sum_t phi(H_t - G_t); in particular the squared
and absolute errors do not increase (Chernozhukov, Fernandez-Val and Galichon 2009 prove the
continuous version).                                         [models.svm.rearrange]

*Proof.* Suppose s < t, H_s < H_t (an inversion) and G_s >= G_t. With A = H_s - G_s,
B = H_t - G_t, A' = H_t - G_s, B' = H_s - G_t we have A + B = A' + B', and both A' and B' lie in
[min(A, B), max(A, B)] (because H_s < H_t and G_t <= G_s). For convex phi this gives
phi(A') + phi(B') <= phi(A) + phi(B). Swapping H_s and H_t therefore does not increase the sum,
and sorting is a finite sequence of such swaps. QED

After rearrangement, p_1 = 1 - H*_1, p_j = H*_{j-1} - H*_j, p_K = H*_{K-1} is a valid
distribution once H* is clipped to [0, 1] (clipping is a projection onto a convex set containing
G, so it does not increase |H - G| either).

The second SVM variant (SVOR, after Chu and Keerthi 2007) learns one score s(x) = w . x shared by
all thresholds. Its distribution comes from a cumulative-logit model in s fitted by cross-fitting,
which is monotone by construction, so no rearrangement is needed. We use a squared hinge on all
thresholds (a smooth variant of their implicit-constraint formulation) so that L-BFGS applies.

## 4. A finite-sample guarantee: conformal risk control

Let users be exchangeable: calibration users 1..n and a new user n+1 are a random sample, in
random order, from the same population. For user i and a strictness level l in [0, 1], recommend
from a fixed item set D of size m the items whose predicted dislike probability is below 1 - l,
and let L_i(l) = (number of recommended items the user dislikes) / m. Then L_i(l) lies in [0, 1]
and is non-increasing and right-continuous in l (the recommended sets shrink as l grows, and
L_i(1) = 0).

**Theorem 7 (Angelopoulos, Bates, Fisch, Lei and Schuster 2024, Theorem 1).** Let
l_hat = inf { l : n/(n+1) * Rhat_n(l) + 1/(n+1) <= eps }, with Rhat_n the mean of L_1..L_n. Then
E[L_{n+1}(l_hat)] <= eps, the expectation taken over calibration and test users together.
                                                              [conformal.risk_control]

Two conditions carry the whole guarantee, and each has a test bed in this project.

* **Exchangeability of users.** On Jester we split users at random, so it holds by design.
* **The loss must be observable.** L_i needs to know which recommended items the user dislikes.
  On the Jester dense block, 99.9% of users rated all ten jokes, so the loss is observed; users
  missing any of the ten are dropped before splitting, which keeps exchangeability. On MovieLens
  only the items a user chose to rate are observed. The guarantee then holds for the observed
  loss, but says nothing about the dislike rate among items the user never rated, which is what
  a recommender is actually exposed to when ratings are missing not at random (Marlin and Zemel
  2009). The synthetic study shows the gap with a known truth.

## References

Angelopoulos, Bates, Fisch, Lei, Schuster. Conformal Risk Control. ICLR 2024.
Bartlett, Jordan, McAuliffe. Convexity, Classification, and Risk Bounds. JASA 2006.
Chernozhukov, Fernandez-Val, Galichon. Improving Point and Interval Estimators of Monotone
Functions by Rearrangement. Biometrika 2009.
Chu, Keerthi. Support Vector Ordinal Regression. Neural Computation 2007.
Frank, Hall. A Simple Approach to Ordinal Classification. ECML 2001.
Marlin, Zemel. Collaborative Prediction and Ranking with Non-Random Missing Data. RecSys 2009.
Platt. Probabilistic Outputs for Support Vector Machines. 1999.
Rockafellar, Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2000.

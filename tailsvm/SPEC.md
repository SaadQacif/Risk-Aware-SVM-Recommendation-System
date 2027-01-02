# Specification of the tailsvm numerical core

This document is the contract that the Python package, the Rust crate and the Julia package all
implement for the numerical core: risk summaries of discrete distributions, ranking keys and
conformal risk control. The models (the threshold and ordinal SVMs, the CVaR-SVM and the
calibrators) exist only in Python and are specified by their docstrings and by
[`docs/theory.md`](../docs/theory.md). Where this document and an implementation disagree, the implementation
has a bug. Version 0.2.3.

## 1. Conformance

An implementation conforms when it accepts exactly the inputs of Section 2, returns the values of
Section 3, reports the errors of Section 6, and passes the shared vectors in
[`testdata/vectors.json`](testdata/vectors.json). Every expected value in those vectors is computed in exact rational
arithmetic by [`scripts/make_vectors.py`](scripts/make_vectors.py), independently of the code under test. In binary64 the three
implementations also perform the same sequence of IEEE operations (Section 5), and the vectors
require them to agree bit for bit on every CVaR value.

## 2. Inputs

**Levels.** A non-empty vector $`v_1 \lt \dots \lt v_K`$ of finite values, strictly increasing, whose
computed spread $`\mathrm{fl}(v_K - v_1)`$ is at most half the largest float of its type. The limit keeps
every sum of gaps finite; exact types have none.

**Rows.** A probability row $`q`$ over the levels has one entry per level. It is accepted when every
entry is finite and at least $`-\tau`$ and its left-to-right sum differs from 1 by at most $`\tau`$, where
$`\tau = \max(10^{-9}, 256 \epsilon)`$ for a floating-point type with machine epsilon $`\epsilon`$ (so
$`\tau = 10^{-9}`$ in binary64) and $`\tau = 0`$ for exact types. When the row's own type is coarser than the
type of the computation (Julia only, Section 5), $`\tau`$ is the larger of the two types' values, so a
row that sums to one in its own type is accepted. An accepted row stands for the distribution

```math
p^{\star} = \frac{q^{+}}{\sum_j q_j^{+}}, \qquad q^{+}_j = \max(q_j, 0),
```

and every function evaluates $`p^{\star}`$. A batch of rows may be empty; its results are empty.

**Levels of risk.** $`\alpha \in (0, 1]`$. NaN is rejected. Every implementation converts $`\alpha`$, like the
levels and the rows, to the type of the computation before the check, so a value of a wider
type that rounds to 0 is rejected, and two levels that become equal are rejected.

**Parameters of the models.** The penalty $`C`$ of the CVaR-SVM, of its certificate and of the
ordinal models is converted to binary64 and then required to be positive and finite, so a $`C`$
of a wider type that rounds to 0 is refused instead of certifying the objective with $`C = 0`$.

**Scalars.** A threshold $`t`$ for $`\Pr(X \le t)`$ may be infinite but not NaN. A distribution error
for the order gap must be non-negative and not NaN. A tolerance for ranking must be non-negative
and not NaN, and in Rust a tolerance is given to a separate function and must be positive. A
penalty weight must be finite and non-negative. A strictness $`\lambda`$ lies in $`[0, 1]`$, and a target
$`\varepsilon`$ in $`(0, 1)`$. A count $`k`$ of items to return is a non-negative integer, and asking for more
items than there are returns all of them.

**Ranking keys.** Two vectors of the same length with no NaN. Infinite keys are allowed.

**Candidate sets.** For conformal risk control, $`n \ge 1`$ users, each with $`m_i \ge 1`$ candidates, a
dislike probability $`p_{ij} \in [0, 1]`$ and a label $`y_{ij} \in \lbrace 0, 1 \rbrace`$ for each. No users, or a user with no
candidates, is refused by the threshold and by `exposure` in all three implementations (Python
`ValueError`, Rust `Error::Candidates`, Julia `ArgumentError`), because the mean loss of
Proposition 20 divides by $`n`$ and by each $`m_i`$. `keep` takes one user's candidates and accepts an
empty list, returning an empty mask, since keeping nothing from nothing needs no division. The
probabilities given to `keep` are checked in the same way, so an invalid input is refused and
never kept. In Julia each score $`1 - p_{ij}`$ is computed in the type of its own user's probabilities,
as `keep` computes it, and stored in the promotion of those types; a score that this type cannot
hold exactly, such as $`1 - 1/3`$ beside binary64 users, is refused, so that the threshold is decided
on exactly the scores that `keep` compares with it.

## 3. Functions and outputs

Write $`d_j = v_{j+1} - v_j`$ and $`F_j = p^{\star}_1 + \dots + p^{\star}_j`$.

**Mean** $`\sum_j p^{\star}_j v_j`$, returned in $`[v_1, v_K]`$.

**Probability** $`\Pr(X \le t) = \sum_{v_j \le t} p^{\star}_j`$, returned in $`[0, 1]`$.

**Lower-tail CVaR** at level $`\alpha`$, computed as

```math
\mathrm{CVaR}_\alpha = v_K - \sum_{j \lt K} d_j \min\Bigl(\frac{F_j}{\alpha}, 1\Bigr)
```

and returned in $`[v_1, v_K]`$. The **variational form** $`\max_k \lbrace v_k - \sum_{j \lt k} d_j F_j / \alpha \rbrace`$
is computed separately as a check. The **rounding bound** of Theorem 19 is

```math
B(v, \alpha) = \gamma_{3K} \, (v_K - v_1) + u \max(\lvert v_1 \rvert, \lvert v_K \rvert) + 3K\eta + 3K \, (v_K - v_1) \, \frac{\eta}{\alpha},
```

with $`u`$ the unit roundoff, $`\eta`$ the smallest positive float and $`\gamma_m = m u / (1 - m u)`$, for the
float type of the computation, and $`v_K - v_1`$ the exact spread of the levels as converted to
that type. It is evaluated in exact rational arithmetic and returned as the smallest float not
below the exact value, so the returned bound is never below $`B`$ and the implementations return
the same bits. When $`3Ku \ge 1`$, where $`\gamma_{3K}`$ is undefined, the bound is the spread $`v_K - v_1`$
rounded up, which holds because the computed and the exact CVaR both lie in $`[v_1, v_K]`$. For
`BigFloat`, which has no subnormals, Julia replaces the constant 3 of the two $`\eta`$ terms by 8 (the
Remark after Theorem 19) and evaluates the expression at the current precision with every
operation rounded upwards and the denominator $`1 - 3Ku`$ rounded downwards; it bounds a CVaR
computed at the same precision. It is zero for exact types.
In Python an exact reference `lower_cvar_exact` evaluates form (A) of Theorem 1 in rational
arithmetic. The **correctly rounded CVaR** (Python `lower_cvar(..., exact=True)`, Rust
`lower_cvar_correctly_rounded`) is the binary64 value nearest to the exact
$`\mathrm{CVaR}_\alpha(p^{\star})`$, ties to even, for levels on which form (B) cancels.

**Wasserstein-1** $`\sum_{j \lt K} d_j \lvert F_P(v_j) - F_Q(v_j) \rvert`$ between two rows on the same levels,
returned in $`[0, v_K - v_1]`$.

**Order gap** $`2e/\alpha`$ for a distribution error $`e`$ (Corollary 3), infinite for an infinite
error. Both arguments are converted to the type of the computation before the multiplication, so a
fixed-width integer cannot overflow in $`2e`$; in Julia rational arguments are computed in
`Rational{BigInt}`.

**Lexicographic rank.** The dense rank, as integers from 1 with 1 the lowest, of the pairs
(primary, secondary) in lexicographic order, so equal pairs share a rank and ranks have no gaps.
Primary values tie only when they are equal. With a tolerance $`\tau \gt 0`$, each finite primary
value $`x`$ is first replaced by its exact cell $`\lfloor x/\tau + 1/2 \rfloor`$, computed in rational arithmetic
wherever the float value may be wrong, and an infinite one is kept, so equal infinite keys tie
for every $`\tau`$ and two values more than $`\tau`$ apart are never reversed. Signed zeros are equal.

**CVaR rank.** The lexicographic rank of the exact pairs $`(\mathrm{CVaR}_\alpha(p^{\star}), \mathbb{E}[p^{\star}])`$ of the
rows, computed as in the corollary to Theorem 19: sort the computed CVaRs, split where neighbours
differ by more than twice the rounding bound, and compare the exact pairs inside every part of
two or more rows. Python (`cvar_rank`, and `score` with `by="cvar"` and no tolerance) and Rust
(`cvar_scores`) implement it; with a tolerance, Python ranks the computed (CVaR, mean) pairs as
above.

**Conformal threshold.** With scores $`s_{ij} = 1 - p_{ij}`$, computed once in the type of the inputs,
and $`C_m(\lambda)`$ the number of disliked candidates with $`s_{ij} \gt \lambda`$ among users with $`m`$ candidates,
the threshold is the smallest $`\lambda`$ in $`\lbrace 0, 1 \rbrace`$ or among the scores of disliked candidates with

```math
\sum_m \frac{C_m(\lambda)}{m} + 1 \le \varepsilon (n + 1),
```

decided in exact rational arithmetic with $`\varepsilon`$ at its exact value. If none qualifies, the
threshold is 1 and the target is infeasible, which happens exactly when $`\varepsilon \lt 1/(n+1)`$.
The result reports the threshold, whether it is feasible, and whether a float pass missed it. `keep`
returns $`s_{ij} \gt \lambda`$ for each candidate. `exposure` returns each user's share of
candidates that are disliked and kept. `risk_floor` returns $`\min(R_0, \varepsilon - 2/(n+1))`$ for
$`R_0 \in [0, 1]`$, the mean loss at strictness 0, and any integer $`n \ge 1`$, with $`n + 1`$
formed exactly and the difference rounded once to the nearest float, so the three implementations
return the same bits for every $`n`$. The nearest float is a correctly rounded value of the bound
and can lie above it by half a unit in the last place. The certified mode (Python and Julia
`certified=true`, Rust `risk_floor_certified`) returns the largest float not above the exact value
for the converted $`R_0`$ and $`\varepsilon`$, again with the same bits. In Python $`n`$ may be
given in any real type whose exact value is a positive integer, which is decided before any
conversion to a float.

**Upper-tail CVaR of losses** (Python `upper_cvar`, used by the CVaR-SVM). For finite losses of
any sign and $`m = \alpha n`$ with integer part $`f`$, the value
$`(\sum_{i \le f} \ell_{(i)} + (m - f)\,\ell_{(f+1)}) / m`$ over the losses sorted in decreasing order, formed exactly
and rounded once to the nearest float, so it lies between the smallest and the largest loss.

**What each implementation provides.** The functions above are in all three, with these
differences, which the shared vectors take into account.

| function | Python | Rust | Julia |
| --- | --- | --- | --- |
| mean, probability, CVaR (direct and variational), $`W_1`$, order gap, rounding bound | yes | yes | yes |
| lexicographic rank, exact or on a grid | yes | yes | yes |
| CVaR rank of the exact pairs | yes | yes | no |
| correctly rounded CVaR | yes | yes | from rational inputs, exactly |
| exact reference CVaR from rational inputs | `lower_cvar_exact` | no | any function on `Rational{BigInt}` |
| conformal threshold, `keep`, `exposure`, `risk_floor` | yes | yes | yes |
| `observed_minus_catalogue` | yes | no | no |

## 4. Order of results and ties

Batch functions return one value per row, in the order of the rows. The conformal candidate
scores are sorted with a stable sort, so equal scores keep the order in which users and their
candidates were given. The top-$`k`$ list keeps the input order among equal scores.

## 5. Arithmetic

**Python** converts every input to binary64 and computes in it, except `lower_cvar_exact` and the
conformal decision, which use rational arithmetic. Integers above $`2^{53}`$ and extended-precision
floats lose precision in the conversion.

**Rust** computes in binary64.

**Julia** computes in one working type, with no conversion to binary64: the promotion of the
element types of the levels and rows and of the type of $`\alpha`$, made closed under division
(`working_type`; integers compute in `Float64`, `BigInt` in `BigFloat`). Every input is converted
to it before it is checked, and every result is a statement about the converted inputs. So a
`Float32` row with `Float64` levels is computed in `Float64` and bounded by the `Float64` bound,
and `cvar_rounding_bound(levels, alpha, W)` gives the bound for a working type `W`; its
two-argument form uses the promotion of the levels and $`\alpha`$, which is the working type of every
row of the same or a coarser type. `Float16`, `Float32`, `Float64`, `BigFloat` and
`Rational{BigInt}` all work, and rational inputs give exact results. `BigFloat` arithmetic uses
the precision current at the call, which must be at least that of `Float16`, 11 bits: the
tolerance of a row's sum, 256 ulps, is then at most $`1/4`$, so an accepted row has a positive
normaliser. A function that checks a row refuses a floating working type of lower precision with
`ArgumentError`, since there the tolerance reaches 1 and a row of zeros would pass.

**Operation order.** Sums are added left to right; the CVaR terms are $`d_j \cdot \min(\mathrm{fl}(F_j/\alpha), 1)`$,
the variational terms $`\mathrm{fl}(F_j/\alpha) \cdot d_j`$, and each normalised entry $`q^{+}_j / s`$ with $`s`$ the
left-to-right sum of the clipped row. No implementation fuses a multiplication with an addition.
In binary64 this makes the CVaR values of the three implementations identical, which the shared
vectors check, and Theorem 19 bounds them all.

## 6. Errors

| condition | Python | Rust | Julia |
| --- | --- | --- | --- |
| invalid levels | `ValueError` | `Error::Levels` | `ArgumentError` |
| invalid row or shape | `ValueError` | `Error::Probabilities` | `ArgumentError` |
| $`\alpha`$ outside $`(0, 1]`$ | `ValueError` | `Error::Alpha` | `ArgumentError` |
| invalid candidate sets or probabilities to keep | `ValueError` | `Error::Candidates` | `ArgumentError` |
| $`\varepsilon`$ outside $`(0, 1)`$ | `ValueError` | `Error::Epsilon` | `ArgumentError` |
| lengths that do not match | `ValueError` | `Error::Length` | `DimensionMismatch` or `ArgumentError` |
| a NaN or out-of-range scalar | `ValueError` | `Error::Argument` | `ArgumentError` |
| a fitted object used before `fit` | `NotFittedError` | not applicable | not applicable |
| a numeric argument that is not real numbers, such as `None`, a string (also a numeric one), a complex number (also a NumPy one with any imaginary part), a date, a duration or an integer beyond the float range, except the estimators' data and labels (next row) | `ValueError` | not applicable: the types are checked when compiling | `MethodError`, from dispatch on `Real` arguments |
| data `X` and labels `y` of `ThresholdSVM`, `OrdinalSVM` and `CVaRSVM` that scikit-learn cannot validate | scikit-learn's error: `ValueError` for most such input, `TypeError` for some Python objects such as complex numbers, dicts and sets, `OverflowError` for integers beyond the float range | not applicable | not applicable |
| a float or other non-rational argument to the exact reference | `TypeError` (`lower_cvar_exact` only) | not applicable | not applicable |
| scores of users that no common type holds exactly | not applicable: every input is binary64 | not applicable | `ArgumentError` |

In Python every numeric argument of the public functions and methods is converted to binary64
before it is checked. Booleans, integers, floats and objects that convert to a real float, such as
`Fraction` and `Decimal`, are accepted in arrays; complex numbers, strings, bytes, dates and
durations are refused, also where NumPy would convert them with no error or only a warning, by
dropping an imaginary part, parsing a string or counting days. A refused or failed conversion
raises the `ValueError` of the argument's check, never an error from inside NumPy, so a caller
needs to catch one exception type for invalid input. The exceptions are the data `X` and labels
`y` of the three estimators, which are validated by scikit-learn and raise its errors, as every
scikit-learn estimator does, `random_state`, which is passed to NumPy, and the exact reference
`lower_cvar_exact`, which takes integers and fractions only and raises `TypeError`.
[`test_input_types.py`](python/tests/test_input_types.py) finds every parameter of every public
function and method from `tailsvm.__all__`, so that a new one cannot be left out, and checks each
numeric one against 28 kinds of input, with the exact message of each in the core; the others
(flags, names, group labels, the featurizer and the exceptions above) are listed there with the
reason.
No function panics or returns NaN for an input it accepts. The Rust batch functions check the
whole batch's shape first and then each row; on an invalid row they return the error, and the
values of other rows may already have been written.

## 7. Guarantees

In exact arithmetic every value is the quantity named in Section 3, and the results of
[`docs/theory.md`](../docs/theory.md) hold as stated. In floating point the following statements are
proved in its Section 11. The computed CVaR is within $`B(v, \alpha)`$ of the exact CVaR of
$`p^{\star}`$ (Theorem 19), so two computed CVaRs that differ by more than $`2B`$ are in the order
of the exact ones. The conformal threshold is exactly the threshold of conformal risk control for
the scores $`\mathrm{fl}(1 - p)`$, and its finite-sample guarantee holds with no rounding term
(Proposition 20). The CVaR rank of Python and Rust is the rank of the exact pairs, and the grid
cells of a ranking with a tolerance are exact (the corollary to Theorem 19). The exact certificate
of the CVaR-SVM, in Python, bounds the suboptimality of any finite weights and their distance to the
optimal weights, independently of the solver's reported convergence status (Proposition 21). The
computed mean, probability and Wasserstein-1 distance are within the bounds of Proposition 22. The
results that Section 3 defines as rounded once from an exact value have that property by
construction. No bound is stated for the variational form of the CVaR or for the fitted models and
their predictions, which are ordinary floating-point computations.

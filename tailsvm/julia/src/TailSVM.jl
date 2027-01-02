# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

"""
    TailSVM

Numerical core of tailsvm: lower-tail CVaR and Wasserstein-1 for discrete distributions over
ordered levels, tail-risk ranking scores, and exact conformal risk control for recommendation
sets. The Python package of the same name holds the models; this package is the generic
reference implementation, exact for rational inputs, and is checked against the same test
vectors. Its contract is `tailsvm/SPEC.md` of the repository.

For levels `v_1 < ... < v_K` with gaps `d_j = v_{j+1} - v_j`, probabilities `p` and
`F_j = p_1 + ... + p_j`,

    CVaR_α = v_K - Σ_{j<K} d_j min(F_j / α, 1) = max_k { v_k - Σ_{j<k} d_j F_j / α },

which is `1/α`-Lipschitz in Wasserstein-1 with a tight constant.

Every function is generic in the number type and computes in one working type, the promotion
of its argument types (`working_type`), to which every input is converted before it is checked.
With `Rational{BigInt}` inputs the results are exact. With `Float64` inputs each function
performs the same IEEE operations as the Python and Rust implementations, so the three agree
bit for bit, and `lower_cvar` is within `cvar_rounding_bound` of the exact value.
"""
module TailSVM

export lower_cvar, lower_cvar_variational, mean_level, prob_at_most, wasserstein1,
       cvar_order_gap, cvar_rounding_bound, working_type, lexicographic, exposure, keep,
       threshold, lambda_hat, risk_floor

# Tolerance on a probability vector's sum and on negative rounding error: none for exact
# types, a few hundred ulps but at least 1e-9 for floating point.
tolerance(::Type{T}) where {T<:AbstractFloat} = max(T(1e-9), 256 * eps(T))
tolerance(::Type{<:Real}) = 0

# A floating working type needs at least the precision of Float16, 11 bits, whose tolerance of
# 256 ulps is 1/4: an accepted row then sums to at least 3/4, so its normaliser is positive. At
# lower precision (a BigFloat set to fewer bits) the tolerance reaches 1 and a row of zeros
# would pass, so such a type is refused.
const MIN_PRECISION = precision(Float16)
precise_enough(::Type{T}) where {T<:AbstractFloat} = precision(T) >= MIN_PRECISION
precise_enough(::Type{<:Real}) = true

# Below this spread, sums of the gaps cannot overflow; exact types have no such limit.
half_max(::Type{T}) where {T<:AbstractFloat} = floatmax(T) / 2
half_max(::Type{<:Real}) = Inf

# The type in which a function computes: the promotion of its argument types, made closed under
# division, so integers compute in Float64, BigInt in BigFloat and Rational{BigInt} exactly.
working(::Type{T}) where {T<:Real} = typeof(one(T) / one(T))

"""
    working_type(levels, p, α)

The number type in which `lower_cvar(levels, p, α)` and the other functions compute: the
promotion of the element types of the levels and the row and of the type of `α`, closed under
division (`Float64` for integers, `BigFloat` for `BigInt`, `Rational{BigInt}` for rationals).
Every input is converted to it first and checked after the conversion, and every result is a
statement about the converted inputs. `cvar_rounding_bound(levels, α, working_type(levels, p, α))`
bounds the rounding error of `lower_cvar(levels, p, α)`.
"""
working_type(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, α::Real) =
    working(promote_type(eltype(levels), eltype(p), typeof(α)))

# Levels converted to W, checked after the conversion: two levels that become equal in W, or a
# level that overflows, are refused.
function check_levels(levels::AbstractVector{<:Real}, ::Type{W}) where {W}
    Base.require_one_based_indexing(levels)
    bad = isempty(levels) || any(x -> !isfinite(W(x)), levels) ||
          any(i -> W(levels[i+1]) <= W(levels[i]), 1:length(levels)-1)
    (bad || !(W(levels[end]) - W(levels[1]) <= half_max(W))) &&
        throw(ArgumentError("levels must be finite, strictly increasing and non-empty, " *
                            "with a spread of at most half the largest float"))
    return nothing
end

# Validates a row converted to W and returns the sum of its clipped entries, the normaliser of
# p* = max(p, 0) / sum(max(p, 0)). Sums are added left to right, as in Python and Rust.
function check(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, ::Type{W}) where {W}
    precise_enough(W) ||
        throw(ArgumentError("the working type needs at least $MIN_PRECISION bits of precision"))
    check_levels(levels, W)
    Base.require_one_based_indexing(p)
    # the row is accepted to the precision in which it was given: a Float32 row summing to one
    # in Float32 is accepted in a Float64 computation
    atol = max(tolerance(W), W(tolerance(working(eltype(p)))))
    length(p) == length(levels) || throw(ArgumentError("p must have one entry per level"))
    raw = zero(W)
    for q in p
        x = W(q)
        (isfinite(x) && x >= -atol) ||
            throw(ArgumentError("p must be a probability vector over the levels"))
        raw += x
    end
    abs(raw - 1) <= atol || throw(ArgumentError("p must be a probability vector over the levels"))
    s = zero(W)
    for q in p
        s += max(W(q), zero(W))
    end
    # at least 1 - atol >= 3/4 by the checks above; kept as a guard against division by zero
    s > 0 || throw(ArgumentError("p must be a probability vector over the levels"))
    return s
end

# α converted to W, then checked: an α that rounds to 0 in W is refused, not divided by.
function check_alpha(α::Real, ::Type{W}) where {W}
    a = W(α)
    (0 < a <= 1) || throw(ArgumentError("α must lie in (0, 1]"))
    return a
end

"""
    mean_level(levels, p)

Mean of the distribution, in `[v_1, v_K]`. Like every function here, it works for any real
element type: `Float32`, `Float64`, `BigFloat`, and `Rational{BigInt}` for exact arithmetic,
computing in `working_type`.
"""
function mean_level(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    W = working(promote_type(eltype(levels), eltype(p)))
    s = check(levels, p, W)
    total = zero(W)
    for (v, q) in zip(levels, p)
        total += (max(W(q), zero(W)) / s) * W(v)
    end
    return clamp(total, W(levels[1]), W(levels[end]))
end

"""`P(X ≤ t)`, in `[0, 1]`; `t` may be infinite but not NaN."""
function prob_at_most(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, t::Real)
    W = working(promote_type(eltype(levels), eltype(p)))
    s = check(levels, p, W)
    isnan(t) && throw(ArgumentError("t must not be NaN"))
    total = zero(W)
    for (v, q) in zip(levels, p)
        W(v) <= t && (total += max(W(q), zero(W)) / s)
    end
    return clamp(total, zero(W), one(W))
end

"""
    lower_cvar(levels, p, α)

Lower-tail `CVaR_α` by `v_K - Σ_j d_j min(F_j / α, 1)`, a sum of non-negative terms, computed in
`working_type(levels, p, α)`. Generic, type-stable and allocation-free for fixed-size types;
exact with `Rational{BigInt}` inputs, and within
`cvar_rounding_bound(levels, α, working_type(levels, p, α))` of the exact value of the converted
inputs in floating point.
"""
function lower_cvar(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, α::Real)
    W = working_type(levels, p, α)
    s = check(levels, p, W)
    a = check_alpha(α, W)
    cdf = zero(W)
    short = zero(W)
    for j in 1:length(levels)-1
        cdf += max(W(p[j]), zero(W)) / s
        short += (W(levels[j+1]) - W(levels[j])) * min(cdf / a, one(W))
    end
    return clamp(W(levels[end]) - short, W(levels[1]), W(levels[end]))
end

"""Lower-tail `CVaR_α` by the variational form, the maximum over `k` of
`v_k - Σ_{j<k} d_j F_j / α`: an independent check of `lower_cvar`, in the same working type."""
function lower_cvar_variational(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                                α::Real)
    W = working_type(levels, p, α)
    s = check(levels, p, W)
    a = check_alpha(α, W)
    cdf = zero(W)
    g = zero(W)
    best = W(levels[1])
    for j in 1:length(levels)-1
        cdf += max(W(p[j]), zero(W)) / s
        g += (cdf / a) * (W(levels[j+1]) - W(levels[j]))
        best = max(best, W(levels[j+1]) - g)
    end
    return clamp(best, W(levels[1]), W(levels[end]))
end

"""
    cvar_rounding_bound(levels, α, W = working_type of the levels and α)

Upper bound on `|lower_cvar(levels, p, α) - CVaR_α(p*)|` for every accepted row `p` whose
computation runs in the floating-point type `W` (docs/theory.md, Theorem 19), the levels, the
row and `α` being converted to `W` first: `γ_{3K} (v_K - v_1) + u max(|v_1|, |v_K|) +
3K η (1 + (v_K - v_1)/α)`, with `u` the unit roundoff and `η` the smallest positive number of
`W`. When `3K u ≥ 1`, where `γ_{3K}` is undefined, it is the spread `v_K - v_1`, a valid bound
because the computed and the exact values both lie in `[v_1, v_K]`. For `Float16`, `Float32` and
`Float64` the expression is evaluated in exact rational arithmetic and returned as the smallest
`W` not below it. For `BigFloat`, which has no subnormals, the constant of the last term is 8
and the expression is evaluated at the current precision with upward rounding (Remark after
Theorem 19); it holds for a `lower_cvar` computed at the same precision. Zero for exact types.
The default `W` is the working type of every row whose element type promotes into the levels'
and `α`'s; for any other row pass `working_type(levels, p, α)`.
"""
cvar_rounding_bound(levels::AbstractVector{<:Real}, α::Real) =
    cvar_rounding_bound(levels, α, working(promote_type(eltype(levels), typeof(α))))

function cvar_rounding_bound(levels::AbstractVector{<:Real}, α::Real,
                             ::Type{W}) where {W<:Union{Float16,Float32,Float64}}
    check_levels(levels, W)
    a = check_alpha(α, W)
    # the expression in exact rational arithmetic, then the smallest W not below it
    Q = Rational{BigInt}
    u, η, m = Q(eps(W)) / 2, Q(nextfloat(zero(W))), 3 * length(levels)
    lo, hi = Q(W(levels[1])), Q(W(levels[end]))
    spread = hi - lo
    exact = if m * u >= 1
        spread  # γ_{3K} is undefined; the spread bounds any error after the projection
    else
        γ = m * u / (1 - m * u)
        γ * spread + u * max(abs(lo), abs(hi)) + m * η * (1 + spread / Q(a))
    end
    exact > Q(floatmax(W)) && return W(Inf)
    f = W(exact)
    while Q(f) < exact
        f = nextfloat(f)
    end
    while f > 0 && Q(prevfloat(f)) >= exact
        f = prevfloat(f)
    end
    return f
end

function cvar_rounding_bound(levels::AbstractVector{<:Real}, α::Real, ::Type{BigFloat})
    check_levels(levels, BigFloat)
    a = check_alpha(α, BigFloat)
    lo, hi, K = BigFloat(levels[1]), BigFloat(levels[end]), length(levels)
    # every operation rounded upwards and the one denominator downwards, so each intermediate
    # is at least its exact value and the result is a bound with no further argument
    return setrounding(BigFloat, RoundUp) do
        u, η, m = eps(BigFloat) / 2, nextfloat(zero(BigFloat)), BigFloat(3K)
        spread = hi - lo
        mu = m * u
        mu >= 1 && return spread
        den = setrounding(() -> 1 - mu, BigFloat, RoundDown)
        γ = mu / den
        (γ * spread + u * max(abs(lo), abs(hi))) + 8 * BigFloat(K) * η * (1 + spread / a)
    end
end

function cvar_rounding_bound(levels::AbstractVector{<:Real}, α::Real, ::Type{W}) where {W<:Real}
    W <: AbstractFloat &&
        throw(ArgumentError("no rounding bound is proved for the floating-point type $W"))
    check_levels(levels, W)
    check_alpha(α, W)
    return zero(W)
end

"""Wasserstein-1 distance `Σ_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`, in `[0, v_K - v_1]`."""
function wasserstein1(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                      q::AbstractVector{<:Real})
    W = working(promote_type(eltype(levels), eltype(p), eltype(q)))
    sp = check(levels, p, W)
    sq = check(levels, q, W)
    Fp, Fq = zero(W), zero(W)
    total = zero(W)
    for j in 1:length(levels)-1
        Fp += max(W(p[j]), zero(W)) / sp
        Fq += max(W(q[j]), zero(W)) / sq
        total += (W(levels[j+1]) - W(levels[j])) * abs(Fp - Fq)
    end
    return clamp(total, zero(W), W(levels[end]) - W(levels[1]))
end

"""Gap in true CVaR above which predictions within W1 distance `error` order two items
correctly: `2 error / α` (sufficient, not necessary). `error` must be non-negative. Both
arguments are converted to one type before the multiplication, the promotion of their types
closed under division (`Float64` for integers), so a fixed-width integer or a narrow float cannot
overflow in `2 error`; rational arguments are computed exactly in `Rational{BigInt}`."""
function cvar_order_gap(error::Real, α::Real)
    T = working(promote_type(typeof(error), typeof(α)))
    W = T <: Rational ? Rational{BigInt} : T
    e, a = W(error), W(α)
    (0 < a <= 1) || throw(ArgumentError("α must lie in (0, 1]"))
    (isnan(e) || e < 0) && throw(ArgumentError("error must be non-negative"))
    return 2e / a
end

"""
    lexicographic(primary, secondary; tol = 0)

Dense rank (integers from 1, higher is better) of the pairs `(primary, secondary)` in
lexicographic order, computed in the keys' own number type. With `tol = 0` primary values tie
only when equal, so a strict primary order is never reversed by the secondary key. With
`tol > 0` finite primary values are first mapped to `floor(x / tol + 1/2)`, computed exactly, so
values in one cell of a grid of spacing `tol` tie, and two values that differ by more than `tol`
are never reversed, whatever their size; an infinite value is its own cell.
Keys must not be NaN; `-0.0` and `0.0` are equal.
"""
# floor(x / tol + 1/2) in exact arithmetic: a float is read at its exact rational value, so two
# values more than tol apart are in different cells whatever their size
function grid_cell(x::Real, tol::Real)
    isfinite(x) || return x
    isinf(tol) && return big(0)
    return floor(BigInt, Rational{BigInt}(x) / Rational{BigInt}(tol) + 1//2)
end

function lexicographic(primary::AbstractVector{<:Real}, secondary::AbstractVector{<:Real};
                       tol::Real = 0)
    length(primary) == length(secondary) || throw(DimensionMismatch("lengths differ"))
    (any(isnan, primary) || any(isnan, secondary)) &&
        throw(ArgumentError("ranking keys must not be NaN"))
    (isnan(tol) || tol < 0) && throw(ArgumentError("tol must be non-negative"))
    # a finite value goes to its exact cell, an infinite value is its own cell
    p = tol == 0 ? [x + zero(x) for x in primary] : Real[grid_cell(x, tol) for x in primary]
    s = [x + zero(x) for x in secondary]
    order = sortperm(collect(zip(p, s)))
    rank = zeros(Int, length(p))
    current = 0
    for (k, i) in enumerate(order)
        if k == 1 || p[i] != p[order[k-1]] || s[i] != s[order[k-1]]
            current += 1
        end
        rank[i] = current
    end
    return rank
end

function check_candidates(p_bad, y_bad)
    (length(p_bad) != length(y_bad) || isempty(p_bad)) &&
        throw(ArgumentError("p_bad and y_bad must match"))
    for (p, y) in zip(p_bad, y_bad)
        (isempty(p) || length(p) != length(y) || any(x -> !(0 <= x <= 1), p) ||
         any(x -> x != 0 && x != 1, y)) &&
            throw(ArgumentError("candidate sets must match and lie in range"))
    end
    return nothing
end

check_lambda(λ::Real) = (0 <= λ <= 1) || throw(ArgumentError("λ must lie in [0, 1]"))

"""Disliked kept candidates per candidate, for every user, at strictness `λ` in `[0, 1]`."""
function exposure(p_bad, y_bad, λ::Real)
    check_candidates(p_bad, y_bad)
    check_lambda(λ)
    return [sum((y[i] for i in eachindex(p, y) if 1 - p[i] > λ); init = zero(eltype(y))) /
            length(p) for (p, y) in zip(p_bad, y_bad)]
end

"""Which candidates of one user are kept at strictness `λ`: `1 - p > λ`, with `1 - p` computed in
the type of `p` and compared with `λ` exactly. These are the scores on which `threshold` decides,
whatever the types of the other users. Every probability must lie in `[0, 1]`, so an invalid
input is never kept."""
function keep(p::AbstractVector{<:Real}, λ::Real)
    check_lambda(λ)
    all(x -> 0 <= x <= 1, p) || throw(ArgumentError("p_bad must lie in [0, 1]"))
    return [1 - q > λ for q in p]
end

"""
    threshold(p_bad, y_bad, ε)

Exact conformal risk control with loss bound 1. Returns `(lambda, feasible, exact_fallback)`:
the infimum over `[0, 1]` of the strictness whose inflated mean calibration loss is at most
`ε` (1 if none), whether some strictness meets the target, and whether the float pass missed
the threshold and an exact search replaced it.

The mean loss jumps only at the scores `1 - p` of disliked candidates, so the infimum is 0 or
one of those values. The condition is decided exactly: with `C_m` the number of disliked
candidates above `λ` among users with `m` candidates, it reads `Σ_m C_m / m + 1 ≤ ε (n + 1)`,
with `ε` at its exact rational value. With `Float64` inputs the result equals the Python and
Rust implementations'.
"""
function threshold(p_bad, y_bad, ε::Real)
    check_candidates(p_bad, y_bad)
    (0 < ε < 1) || throw(ArgumentError("ε must lie in (0, 1)"))
    n = length(p_bad)
    # Each score is 1 - q in the type of its own user's probabilities, exactly as `keep` and
    # `exposure` compute it. The scores are stored in the promotion of those types, and a
    # score that this type cannot hold exactly is refused, so the threshold is decided on the
    # very scores that `keep` later compares with it (Proposition 20).
    T = mapreduce(p -> typeof(1 - zero(eltype(p))), promote_type, p_bad)
    W = typeof(one(T) / 1)
    b, sizes = T[], Int[]
    for (p, y) in zip(p_bad, y_bad)
        for (q, v) in zip(p, y)
            if v > 0
                s = 1 - q
                t = T(s)
                t == s || throw(ArgumentError("the scores 1 - p of all users must be " *
                                              "representable in one number type"))
                push!(b, t)
                push!(sizes, length(p))
            end
        end
    end
    order = sortperm(b)  # stable: equal scores keep their order, as in Python and Rust
    b, sizes = b[order], sizes[order]
    w = [one(W) / (n * m) for m in sizes]
    above = vcat(reverse(cumsum(reverse(w))), zero(W))
    candidates = unique(sort(vcat(zero(T), b, one(T))))
    float_ok(λ) = W(n) / W(n + 1) * above[searchsortedlast(b, λ) + 1] + one(W) / W(n + 1) <= ε
    εq = Rational{BigInt}(ε)
    function meets(i)
        first = searchsortedlast(b, candidates[i]) + 1
        counts = Dict{Int,Int}()
        for m in @view sizes[first:end]
            counts[m] = get(counts, m, 0) + 1
        end
        lhs = one(Rational{BigInt}) + sum((big(c) // m for (m, c) in counts);
                                         init = zero(Rational{BigInt}))
        return lhs <= εq * (n + 1)
    end
    i = something(findfirst(float_ok, candidates), length(candidates) + 1)
    confirmed = (i > length(candidates) || meets(i)) && (i == 1 || !meets(i - 1))
    if !confirmed
        lo, hi = 1, length(candidates) + 1
        while lo < hi
            mid = (lo + hi) ÷ 2
            if meets(mid)
                hi = mid
            else
                lo = mid + 1
            end
        end
        i = lo
    end
    feasible = i <= length(candidates)
    return (lambda = feasible ? candidates[i] : one(T), feasible = feasible,
            exact_fallback = !confirmed)
end

"""
    lambda_hat(p_bad, y_bad, ε)

The exact conformal threshold of `threshold` (1 when the target cannot be met). With rational
inputs the computation is exact.
"""
lambda_hat(p_bad, y_bad, ε::Real) = threshold(p_bad, y_bad, ε).lambda

"""
    risk_floor(r0, n, ε; certified = false)

`min(r0, ε - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean loss `r0`
in `[0, 1]` at strictness 0 over all `n + 1` users, before the expectation. At strictness 0 a
candidate with dislike probability 1 is not kept, so `r0` is the mean of `exposure` at 0 and not
the mean loss of recommending every candidate.

`n + 1` is formed as a `BigInt`, so it cannot overflow. Exact for rational arguments; for
`Float16`, `Float32` and `Float64` the difference is computed exactly and rounded once, to
nearest, so the result equals the Python and Rust implementations' and can lie above the exact
bound by half a unit in the last place. With `certified = true` a floating result, `BigFloat`
included, is the largest number of its type not above the exact value, so it is itself a lower
bound.
"""
function risk_floor(r0::Real, n::Integer, ε::Real; certified::Bool = false)
    n >= 1 || throw(ArgumentError("n must be a positive integer"))
    (0 <= r0 <= 1) || throw(ArgumentError("r0 must lie in [0, 1]"))
    (0 < ε < 1) || throw(ArgumentError("ε must lie in (0, 1)"))
    T = working(promote_type(typeof(r0), typeof(ε)))
    certified && T <: AbstractFloat &&
        return rounded_down(T, min(Rational{BigInt}(r0), Rational{BigInt}(ε) - 2 // (big(n) + 1)))
    T <: AbstractFloat && !(T <: Union{Float16,Float32,Float64}) &&
        return min(T(r0), T(ε) - 2 / (big(n) + 1))  # BigFloat, in its own arithmetic
    floor = Rational{BigInt}(ε) - 2 // (big(n) + 1)
    T <: AbstractFloat || return min(Rational{BigInt}(r0), floor)
    Rational{BigInt}(r0) <= floor && return T(r0)
    return nearest(T, floor)
end

# The largest element of T not above the rational x, for x within the range of T.
function rounded_down(::Type{T}, x::Rational{BigInt}) where {T<:AbstractFloat}
    Q = Rational{BigInt}
    lo = T(x)  # within a few ulps; step to the largest float not above x
    while Q(lo) > x
        lo = prevfloat(lo)
    end
    while Q(nextfloat(lo)) <= x
        lo = nextfloat(lo)
    end
    return lo
end

# The element of T nearest the rational x, ties to even.
function nearest(::Type{T}, x::Rational{BigInt}) where {T<:Union{Float16,Float32,Float64}}
    Q = Rational{BigInt}
    lo = rounded_down(T, x)
    Q(lo) == x && return lo
    hi = nextfloat(lo)
    below, above = x - Q(lo), Q(hi) - x
    below < above && return lo
    above < below && return hi
    return iseven(reinterpret(Unsigned, lo)) ? lo : hi
end

end

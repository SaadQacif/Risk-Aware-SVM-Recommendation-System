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

Every function is generic in the number type. With `Rational{BigInt}` inputs the results are
exact. With `Float64` inputs each function performs the same IEEE operations as the Python and
Rust implementations, so the three agree bit for bit, and `lower_cvar` is within
`cvar_rounding_bound` of the exact value.
"""
module TailSVM

export lower_cvar, lower_cvar_variational, mean_level, prob_at_most, wasserstein1,
       cvar_order_gap, cvar_rounding_bound, lexicographic, exposure, keep, threshold,
       lambda_hat, risk_floor

# Tolerance on a probability vector's sum and on negative rounding error: none for exact
# types, a few hundred ulps but at least 1e-9 for floating point.
tolerance(::Type{T}) where {T<:AbstractFloat} = max(T(1e-9), 256 * eps(T))
tolerance(::Type{<:Real}) = 0

# Below this spread, sums of the gaps cannot overflow; exact types have no such limit.
half_max(::Type{T}) where {T<:AbstractFloat} = floatmax(T) / 2
half_max(::Type{<:Real}) = Inf

function check_levels(levels::AbstractVector{<:Real})
    Base.require_one_based_indexing(levels)
    (isempty(levels) || any(!isfinite, levels) ||
     any(i -> levels[i+1] <= levels[i], 1:length(levels)-1) ||
     !(levels[end] - levels[1] <= half_max(eltype(levels)))) &&
        throw(ArgumentError("levels must be finite, strictly increasing and non-empty, " *
                            "with a spread of at most half the largest float"))
    return nothing
end

# Validates a row and returns the sum of its clipped entries, the normaliser of
# p* = max(p, 0) / sum(max(p, 0)). Sums are added left to right, as in Python and Rust.
function check(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    check_levels(levels)
    Base.require_one_based_indexing(p)
    atol = tolerance(promote_type(eltype(levels), eltype(p)))
    length(p) == length(levels) || throw(ArgumentError("p must have one entry per level"))
    raw = zero(eltype(p))
    for q in p
        (isfinite(q) && q >= -atol) ||
            throw(ArgumentError("p must be a probability vector over the levels"))
        raw += q
    end
    abs(raw - 1) <= atol || throw(ArgumentError("p must be a probability vector over the levels"))
    s = zero(eltype(p))
    for q in p
        s += max(q, zero(q))
    end
    return s
end

check_alpha(α::Real) = (0 < α <= 1) || throw(ArgumentError("α must lie in (0, 1]"))

clamp_levels(x, levels) = clamp(x, levels[1], levels[end])

"""
    mean_level(levels, p)

Mean of the distribution, in `[v_1, v_K]`. Like every function here, it works for any real
element type: `Float32`, `Float64`, `BigFloat`, and `Rational{BigInt}` for exact arithmetic.
"""
function mean_level(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    s = check(levels, p)
    total = zero(promote_type(eltype(levels), typeof(zero(eltype(p)) / s)))
    for (v, q) in zip(levels, p)
        total += (max(q, zero(q)) / s) * v
    end
    return clamp_levels(total, levels)
end

"""`P(X ≤ t)`, in `[0, 1]`; `t` may be infinite but not NaN."""
function prob_at_most(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, t::Real)
    s = check(levels, p)
    isnan(t) && throw(ArgumentError("t must not be NaN"))
    total = zero(eltype(p)) / s
    for (v, q) in zip(levels, p)
        v <= t && (total += max(q, zero(q)) / s)
    end
    return clamp(total, zero(total), one(total))
end

"""
    lower_cvar(levels, p, α)

Lower-tail `CVaR_α` by `v_K - Σ_j d_j min(F_j / α, 1)`, a sum of non-negative terms. Generic,
type-stable and allocation-free; exact with `Rational{BigInt}` inputs, and within
`cvar_rounding_bound(levels, α)` of the exact value in floating point.
"""
function lower_cvar(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, α::Real)
    s = check(levels, p)
    check_alpha(α)
    cdf = zero(eltype(p)) / s
    W = typeof(cdf / α)
    short = zero(promote_type(eltype(levels), W))
    for j in 1:length(levels)-1
        cdf += max(p[j], zero(p[j])) / s
        short += (levels[j+1] - levels[j]) * min(cdf / α, one(W))
    end
    return clamp_levels(levels[end] - short, levels)
end

"""Lower-tail `CVaR_α` by the variational form, the maximum over `k` of
`v_k - Σ_{j<k} d_j F_j / α`: an independent check of `lower_cvar`."""
function lower_cvar_variational(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                                α::Real)
    s = check(levels, p)
    check_alpha(α)
    cdf = zero(eltype(p)) / s
    T = promote_type(eltype(levels), typeof(cdf / α))
    g = zero(T)
    best = T(levels[1])
    for j in 1:length(levels)-1
        cdf += max(p[j], zero(p[j])) / s
        g += (cdf / α) * (levels[j+1] - levels[j])
        best = max(best, levels[j+1] - g)
    end
    return clamp_levels(best, levels)
end

"""
    cvar_rounding_bound(levels, α)

Upper bound on `|lower_cvar(levels, p, α) - CVaR_α(p*)|` for every accepted row `p`, for a
binary floating-point type with round-to-nearest and gradual underflow (docs/theory.md,
Theorem 19): `γ_{3K} (v_K - v_1) + u max(|v_1|, |v_K|) + 3K η (1 + (v_K - v_1)/α)`, with
`u = eps/2` and `η` the smallest positive float, evaluated in exact rational arithmetic and
returned as the smallest float not below it. Zero for exact types.
"""
function cvar_rounding_bound(levels::AbstractVector{T}, α::Real) where {T<:AbstractFloat}
    check_levels(levels)
    check_alpha(α)
    # BigFloat has no subnormals and an exponent range too wide for its smallest value to be
    # written as a rational, so it keeps the bound in its own arithmetic, stepped upwards
    u, η, K = eps(T) / 2, nextfloat(zero(T)), length(levels)
    spread = levels[end] - levels[1]
    γ = 3K * u / (1 - 3K * u)
    big = max(abs(levels[1]), abs(levels[end]))
    total = (γ * spread + u * big) + (3K * η + 3K * (spread * (η / T(α))))
    for _ in 1:8
        total = nextfloat(total)
    end
    return total
end
function cvar_rounding_bound(levels::AbstractVector{T},
                             α::Real) where {T<:Union{Float16,Float32,Float64}}
    check_levels(levels)
    check_alpha(α)
    # the expression in exact rational arithmetic, then the smallest T not below it
    Q = Rational{BigInt}
    u, η, m = Q(eps(T)) / 2, Q(nextfloat(zero(T))), 3 * length(levels)
    lo, hi = Q(levels[1]), Q(levels[end])
    spread = hi - lo
    γ = m * u / (1 - m * u)
    exact = γ * spread + u * max(abs(lo), abs(hi)) + m * η * (1 + spread / Q(T(α)))
    exact > Q(floatmax(T)) && return T(Inf)
    f = T(exact)
    while Q(f) < exact
        f = nextfloat(f)
    end
    while f > 0 && Q(prevfloat(f)) >= exact
        f = prevfloat(f)
    end
    return f
end
function cvar_rounding_bound(levels::AbstractVector{<:Real}, α::Real)
    check_levels(levels)
    check_alpha(α)
    return zero(eltype(levels))
end

"""Wasserstein-1 distance `Σ_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`, in `[0, v_K - v_1]`."""
function wasserstein1(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                      q::AbstractVector{<:Real})
    sp = check(levels, p)
    sq = check(levels, q)
    Fp, Fq = zero(eltype(p)) / sp, zero(eltype(q)) / sq
    total = zero(promote_type(eltype(levels), typeof(Fp), typeof(Fq)))
    for j in 1:length(levels)-1
        Fp += max(p[j], zero(p[j])) / sp
        Fq += max(q[j], zero(q[j])) / sq
        total += (levels[j+1] - levels[j]) * abs(Fp - Fq)
    end
    return clamp(total, zero(total), levels[end] - levels[1])
end

"""Gap in true CVaR above which predictions within W1 distance `error` order two items
correctly: `2 error / α` (sufficient, not necessary). `error` must be non-negative."""
function cvar_order_gap(error::Real, α::Real)
    check_alpha(α)
    (isnan(error) || error < 0) && throw(ArgumentError("error must be non-negative"))
    return 2error / α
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

"""Which candidates of one user are kept at strictness `λ`: `1 - p > λ`. Every probability
must lie in `[0, 1]`, so an invalid input is never kept."""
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
    T = typeof(one(eltype(first(p_bad))) - zero(eltype(first(p_bad))))
    W = typeof(one(T) / 1)
    b, sizes = T[], Int[]
    for (p, y) in zip(p_bad, y_bad)
        for (q, v) in zip(p, y)
            if v > 0
                push!(b, 1 - q)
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

"""`min(r0, ε - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean loss
`r0` in `[0, 1]` of recommending every candidate over all `n + 1` users, before the
expectation; exact for rational arguments."""
function risk_floor(r0::Real, n::Integer, ε::Real)
    n >= 1 || throw(ArgumentError("n must be a positive integer"))
    (0 <= r0 <= 1) || throw(ArgumentError("r0 must lie in [0, 1]"))
    (0 < ε < 1) || throw(ArgumentError("ε must lie in (0, 1)"))
    return min(r0, ε - 2 // (n + 1))
end

end

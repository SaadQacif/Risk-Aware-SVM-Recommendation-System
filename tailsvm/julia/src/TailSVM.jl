"""
    TailSVM

Numerical core of tailsvm: lower-tail CVaR and Wasserstein-1 for discrete distributions over
ordered levels, tail-risk ranking scores, and exact conformal risk control for recommendation
sets. The Python package of the same name holds the models; this package holds the numerics and
is checked against the same test vectors.

For levels `v_1 < ... < v_K` with probabilities `p` and `F_j = p_1 + ... + p_j`,

    CVaR_α = (1/α) Σ_j v_j min(p_j, (α - F_{j-1})⁺) = max_c { c - E[(c - X)⁺] / α },

which is `1/α`-Lipschitz in Wasserstein-1 with a tight constant.
"""
module TailSVM

export lower_cvar, lower_cvar_variational, mean_level, prob_at_most, wasserstein1,
       cvar_order_gap, lexicographic, exposure, lambda_hat, risk_floor

# Tolerance on a probability vector's sum and on negative rounding error: none for exact
# types, a few hundred ulps but at least 1e-9 for floating point.
tolerance(::Type{T}) where {T<:AbstractFloat} = max(T(1e-9), 256 * eps(T))
tolerance(::Type{<:Real}) = 0

function check(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    Base.require_one_based_indexing(levels, p)
    (isempty(levels) || any(!isfinite, levels) ||
     any(i -> levels[i+1] <= levels[i], 1:length(levels)-1)) &&
        throw(ArgumentError("levels must be finite, strictly increasing and non-empty"))
    atol = tolerance(promote_type(eltype(levels), eltype(p)))
    (length(p) != length(levels) || any(x -> !isfinite(x) || x < -atol, p) ||
     abs(sum(p) - 1) > atol) &&
        throw(ArgumentError("p must be a probability vector over the levels"))
    return nothing
end

check_alpha(α::Real) = (0 < α <= 1) || throw(ArgumentError("α must lie in (0, 1]"))

"""
    mean_level(levels, p)

Mean of the distribution. Like every function here, it works for any real element type:
`Float32`, `Float64`, `BigFloat`, and `Rational{BigInt}` for exact arithmetic.
"""
function mean_level(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    check(levels, p)
    return sum(v * max(q, zero(q)) for (v, q) in zip(levels, p))
end

"""`P(X ≤ t)`."""
function prob_at_most(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, t::Real)
    check(levels, p)
    return sum((max(q, zero(q)) for (v, q) in zip(levels, p) if v <= t); init = zero(eltype(p)))
end

"""
    lower_cvar(levels, p, α)

Lower-tail `CVaR_α` by the closed form (A). Generic in the element types, type-stable and
allocation-free; with `Rational{BigInt}` inputs the result is exact.
"""
function lower_cvar(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real}, α::Real)
    check(levels, p)
    check_alpha(α)
    W = typeof(zero(eltype(p)) / α)
    total = zero(promote_type(eltype(levels), W))
    before = zero(eltype(p))
    for (v, q) in zip(levels, p)
        q = max(q, zero(q))
        # weights formed after dividing by α, so a tiny α neither underflows nor cancels
        total += v * min(q / α, max(one(W) - before / α, zero(W)))
        before += q
    end
    return total
end

"""Lower-tail `CVaR_α` by the variational form (C), maximised over the levels."""
function lower_cvar_variational(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                                α::Real)
    check(levels, p)
    check_alpha(α)
    value(c) = c - sum(max(q, zero(q)) * max(c - v, zero(c)) for (v, q) in zip(levels, p)) / α
    return maximum(value, levels)
end

"""Wasserstein-1 distance `Σ_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`."""
function wasserstein1(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real},
                      q::AbstractVector{<:Real})
    check(levels, p)
    check(levels, q)
    Fp, Fq = zero(eltype(p)), zero(eltype(q))
    total = zero(promote_type(eltype(levels), eltype(p), eltype(q)))
    for j in 1:length(levels)-1
        Fp += p[j]
        Fq += q[j]
        total += (levels[j+1] - levels[j]) * abs(Fp - Fq)
    end
    return total
end

"""Gap in true CVaR above which predictions within W1 distance `error` order two items
correctly: `2 error / α` (sufficient, not necessary)."""
function cvar_order_gap(error, α)
    check_alpha(α)
    return 2error / α
end

"""Dense rank (higher is better) of the pairs `(primary, secondary)` in lexicographic order,
with primary values equal to 12 decimals counted as tied."""
function lexicographic(primary, secondary)
    length(primary) == length(secondary) || throw(DimensionMismatch("lengths differ"))
    p = round.(Float64.(primary); digits = 12)
    s = Float64.(secondary)
    order = sortperm(collect(zip(p, s)))
    rank = zeros(length(p))
    current = 0.0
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

"""Disliked kept candidates per candidate, for every user, at strictness `λ`."""
function exposure(p_bad, y_bad, λ::Real)
    check_candidates(p_bad, y_bad)
    return [sum((y[i] for i in eachindex(p, y) if 1 - p[i] > λ); init = zero(eltype(y))) /
            length(p) for (p, y) in zip(p_bad, y_bad)]
end

"""
    lambda_hat(p_bad, y_bad, ε)

Exact conformal risk control threshold with loss bound 1: the infimum over `[0, 1]` of the
strictness whose inflated mean calibration loss is at most `ε`. The mean loss jumps only at
`1 - p` of disliked candidates, so the infimum is 0 or one of those values. With rational
inputs the computation is exact; with floating point it repeats the Python implementation's
operations, so the two return the same threshold.
"""
function lambda_hat(p_bad, y_bad, ε::Real)
    check_candidates(p_bad, y_bad)
    (0 < ε < 1) || throw(ArgumentError("ε must lie in (0, 1)"))
    n = length(p_bad)
    T = typeof(one(eltype(first(p_bad))) - zero(eltype(first(p_bad))))
    W = typeof(one(T) / 1)
    b, w = T[], W[]
    for (p, y) in zip(p_bad, y_bad)
        for (q, v) in zip(p, y)
            if v > 0
                push!(b, 1 - q)
                push!(w, one(W) / (n * length(p)))
            end
        end
    end
    order = sortperm(b)
    b, w = b[order], w[order]
    above = vcat(reverse(cumsum(reverse(w))), zero(W))
    candidates = unique(sort(vcat(zero(T), b, one(T))))
    for λ in candidates
        risk = above[searchsortedlast(b, λ) + 1]
        if W(n) / W(n + 1) * risk + one(W) / W(n + 1) <= ε
            return λ
        end
    end
    return one(T)
end

"""`min(r0, ε - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean loss
`r0` of recommending every candidate over all `n + 1` users, before the expectation."""
risk_floor(r0, n, ε) = min(r0, ε - 2 / (n + 1))

end

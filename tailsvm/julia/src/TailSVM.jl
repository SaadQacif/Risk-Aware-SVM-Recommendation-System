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

const ATOL = 1e-9

function check(levels::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    (isempty(levels) || any(diff(levels) .<= 0)) &&
        throw(ArgumentError("levels must be strictly increasing and non-empty"))
    (length(p) != length(levels) || any(x -> !isfinite(x) || x < -ATOL, p) ||
     abs(sum(p) - 1) > ATOL) &&
        throw(ArgumentError("p must be a probability vector over the levels"))
    return nothing
end

check_alpha(α) = (0 < α <= 1) || throw(ArgumentError("α must lie in (0, 1]"))

"""Mean of the distribution."""
function mean_level(levels, p)
    check(levels, p)
    return sum(levels .* max.(p, 0))
end

"""`P(X ≤ t)`."""
function prob_at_most(levels, p, t)
    check(levels, p)
    return sum(max.(p, 0)[levels .<= t]; init = 0.0)
end

"""Lower-tail `CVaR_α` by the closed form (A)."""
function lower_cvar(levels, p, α)
    check(levels, p)
    check_alpha(α)
    before, total = 0.0, 0.0
    for (v, q) in zip(levels, p)
        q = max(q, 0.0)
        # weights formed after dividing by α, so a tiny α neither underflows nor cancels
        total += v * min(q / α, max(1 - before / α, 0.0))
        before += q
    end
    return total
end

"""Lower-tail `CVaR_α` by the variational form (C), maximised over the levels."""
function lower_cvar_variational(levels, p, α)
    check(levels, p)
    check_alpha(α)
    value(c) = c - sum(max.(p, 0) .* max.(c .- levels, 0)) / α
    return maximum(value, levels)
end

"""Wasserstein-1 distance `Σ_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|`."""
function wasserstein1(levels, p, q)
    check(levels, p)
    check(levels, q)
    Fp, Fq = cumsum(p), cumsum(q)
    return sum(diff(levels) .* abs.(Fp[1:end-1] .- Fq[1:end-1]); init = 0.0)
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
function exposure(p_bad, y_bad, λ)
    check_candidates(p_bad, y_bad)
    return [sum(y[(1 .- p) .> λ]; init = 0.0) / length(p) for (p, y) in zip(p_bad, y_bad)]
end

"""
    lambda_hat(p_bad, y_bad, ε)

Exact conformal risk control threshold with loss bound 1: the infimum over `[0, 1]` of the
strictness whose inflated mean calibration loss is at most `ε`. The mean loss jumps only at
`1 - p` of disliked candidates, so the infimum is 0 or one of those values.
"""
function lambda_hat(p_bad, y_bad, ε)
    check_candidates(p_bad, y_bad)
    (0 < ε < 1) || throw(ArgumentError("ε must lie in (0, 1)"))
    n = length(p_bad)
    b, w = Float64[], Float64[]
    for (p, y) in zip(p_bad, y_bad)
        for (q, v) in zip(p, y)
            if v > 0
                push!(b, 1 - q)
                push!(w, 1 / (n * length(p)))
            end
        end
    end
    order = sortperm(b)
    b, w = b[order], w[order]
    above = vcat(reverse(cumsum(reverse(w))), 0.0)
    candidates = unique(sort(vcat(0.0, b, 1.0)))
    for λ in candidates
        risk = above[searchsortedlast(b, λ) + 1]
        if n / (n + 1) * risk + 1 / (n + 1) <= ε
            return λ
        end
    end
    return 1.0
end

"""`min(r0, ε - 2/(n+1))`, the lower bound on the expected loss at `lambda_hat` for a mean loss
`r0` of recommending every candidate over all `n + 1` users, before the expectation."""
risk_floor(r0, n, ε) = min(r0, ε - 2 / (n + 1))

end

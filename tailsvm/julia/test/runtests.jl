# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

using Test
using TailSVM

include("vectors.jl")

@testset "TailSVM" begin
    @testset "CVaR against exact values, and bit for bit against Python" begin
        for c in CVAR
            a = lower_cvar(c.levels, c.probs, c.alpha)
            b = lower_cvar_variational(c.levels, c.probs, c.alpha)
            @test a === c.python
            @test b === c.python_variational
            @test cvar_rounding_bound(c.levels, c.alpha) === c.bound
            if c.float_case  # within the proven bound of the exact value
                @test abs(Rational{BigInt}(a) - c.exact.value) <= Rational{BigInt}(c.bound)
                @test abs(Rational{BigInt}(b) - c.exact.value) <= 2 * Rational{BigInt}(c.bound)
            else
                @test isapprox(a, c.value; atol = 1e-9)
                @test isapprox(b, c.value; atol = 1e-9)
            end
        end
    end
    @testset "rounding bound in Float32, Float64 and BigFloat" begin
        for T in (Float32, Float64, BigFloat), c in CVAR
            l, p, a = T.(c.levels), T.(c.probs), T(c.alpha)
            r = try
                lower_cvar(l, p, a)
            catch e
                e isa ArgumentError || rethrow()
                continue  # levels or α that this type cannot represent
            end
            # the exact CVaR of the normalised row p*, in rational arithmetic
            q = Rational{BigInt}.(max.(p, zero(T)))
            exact = lower_cvar(Rational{BigInt}.(l), q ./ sum(q), Rational{BigInt}(a))
            @test abs(Rational{BigInt}(r) - exact) <= Rational{BigInt}(cvar_rounding_bound(l, a))
        end
    end
    @testset "Wasserstein-1 and the Lipschitz bound" begin
        for c in W1S
            d = wasserstein1(c.levels, c.p, c.q)
            @test isapprox(d, c.value; atol = 1e-9)
            for α in (0.1, 0.5, 1.0)
                gap = abs(lower_cvar(c.levels, c.p, α) - lower_cvar(c.levels, c.q, α))
                @test gap <= d / α + 1e-9
            end
        end
    end
    @testset "conformal threshold matches the exact enumeration" begin
        for c in CRC
            th = threshold(c.p_bad, c.y_bad, c.epsilon)
            @test (th.lambda, th.feasible) == (c.lambda, c.feasible)
            @test lambda_hat(c.p_bad, c.y_bad, c.epsilon) == c.lambda
        end
    end
    @testset "lexicographic ranks match sorting" begin
        for c in LEX
            @test lexicographic(c.primary, c.secondary) == c.rank
        end
        for c in LEX_TOL
            @test lexicographic(c.primary, c.secondary; tol = c.tol) == c.rank
        end
        # x / tol overflows to Inf for both large keys, which then share a cell
        @test lexicographic([1e300, 1.0000001e300, 0.0], zeros(3); tol = 1e-10) == [2, 3, 1]
    @test lexicographic([Inf, Inf, 1.0, -Inf], zeros(4); tol = Inf) == [3, 3, 2, 1]
    @test isfinite(cvar_rounding_bound(collect(range(-4e307, 4e307; length = 50)), 0.5))
    end
    @testset "exact rational arithmetic reproduces the exact values" begin
        for c in CVAR
            levels = Rational{BigInt}.(c.levels)
            @test lower_cvar(levels, c.exact.probs, c.exact.alpha) == c.exact.value
            @test lower_cvar_variational(levels, c.exact.probs, c.exact.alpha) == c.exact.value
        end
    end
    @testset "BigFloat at 256 bits and Float32" begin
        setprecision(BigFloat, 256) do
            for c in CVAR
                v = lower_cvar(BigFloat.(c.levels), BigFloat.(c.exact.probs), BigFloat(c.exact.alpha))
                # the error scales with the spread of the levels, not with the value
                @test abs(v - c.exact.value) <= big(10)^-60 * (1 + maximum(abs, c.levels))
            end
        end
        for c in CVAR
            c.float_case && continue  # covered by the rounding-bound test above
            # skip the edge cases whose tiny masses or levels Float32 cannot represent
            any(x -> x != 0 && Float32(x) == 0, c.probs) && continue
            Float32(c.alpha) == 0 && continue
            v = lower_cvar(Float32.(c.levels), Float32.(c.probs), Float32(c.alpha))
            @test isapprox(v, c.value; atol = 1e-4 * (1 + abs(c.value)))
        end
    end
    @testset "type stability and allocations" begin
        c = CVAR[1]
        for T in (Float32, Float64, BigFloat, Rational{BigInt})
            l, p, a = T.(c.levels), T.(c.exact.probs), T(c.exact.alpha)
            @test (@inferred lower_cvar(l, p, a)) isa T
            @test (@inferred lower_cvar_variational(l, p, a)) isa T
            @test (@inferred wasserstein1(l, p, p)) isa T
            @test (@inferred mean_level(l, p)) isa T
        end
        # force specialisation on the function and its arguments, so the measurement does not
        # count the boxing of an unspecialised call
        function allocs(f::F, args::Vararg{Any,N}) where {F,N}
            f(args...)
            return @allocated f(args...)
        end
        l, p, a = c.levels, c.probs, c.alpha
        @test allocs(lower_cvar, l, p, a) == 0
        @test allocs(lower_cvar_variational, l, p, a) == 0
        @test allocs(wasserstein1, l, p, p) == 0
    end
    @testset "Theorem 2 is tight, in exact arithmetic" begin
        for (α, x, d) in ((1 // 3, 2 // 1, 1 // 2), (1 // 10, -1 // 1, 3 // 1))
            levels = [x, x + d, x + d + 1]
            P = [α, 0, 1 - α]
            Q = [0, α, 1 - α]
            @test wasserstein1(levels, P, Q) == α * d
            @test lower_cvar(levels, Q, α) - lower_cvar(levels, P, α) == d
        end
    end
    @testset "conformal threshold in exact arithmetic" begin
        p = [[1 // 5, 7 // 10], [2 // 5, 1 // 10], [1 // 2, 1 // 4]]
        y = [[1 // 1, 0 // 1], [0 // 1, 1 // 1], [1 // 1, 1 // 1]]
        λ = lambda_hat(p, y, 9 // 10)
        @test λ isa Rational
        n = 3
        loss = exposure(p, y, λ)
        @test n // (n + 1) * sum(loss) / n + 1 // (n + 1) <= 9 // 10
    end
    @testset "invalid input" begin
        @test_throws ArgumentError lower_cvar([1.0, NaN], [0.5, 0.5], 0.5)
        @test_throws ArgumentError lower_cvar([1.0, Inf], [0.5, 0.5], 0.5)
        @test_throws ArgumentError lower_cvar([1 // 1, 2 // 1], [1 // 2, 1 // 3], 1 // 2)
        @test_throws ArgumentError lower_cvar(Float64[], Float64[], 0.5)
        @test_throws ArgumentError lower_cvar([-1e308, 1e308], [0.5, 0.5], 0.5)
        @test_throws ArgumentError prob_at_most([0.0, 1.0], [0.5, 0.5], NaN)
        @test_throws ArgumentError cvar_order_gap(NaN, 0.5)
        @test_throws ArgumentError cvar_order_gap(-1.0, 0.5)
        @test_throws ArgumentError lexicographic([NaN, 1.0], [0.0, 0.0])
        @test_throws ArgumentError exposure([[0.5]], [[1.0]], NaN)
        @test_throws ArgumentError keep([-0.5, 0.2], 1.0)
        @test keep([0.1, 0.6, 0.3], 0.5) == [true, false, true]
    end
    @testset "defects found in review" begin
        # a strict CVaR gap of 4e-13 is not reversed by the mean
        levels = [0.0, 1.0, 2.0]
        A, B = [0.5, 0.0, 0.5], [0.5 - 2e-13, 0.5 + 2e-13, 0.0]
        c = [lower_cvar(levels, A, 0.5), lower_cvar(levels, B, 0.5)]
        m = [mean_level(levels, A), mean_level(levels, B)]
        @test c[2] - c[1] > 2 * cvar_rounding_bound(levels, 0.5)
        @test lexicographic(c, m) == [1, 2]
        @test lexicographic(c, m; tol = 1e-12) == [2, 1]
        @test lexicographic([-0.0, 0.0], [1.0, 1.0]) == [1, 1]
        # both forms are exact at the smallest scales
        @test lower_cvar([0.0, 1e-200], [1e-200, 1.0], 1e-200) == 0.0
        @test lower_cvar_variational([0.0, 1e-200], [1e-200, 1.0], 1e-200) == 0.0
        # results stay in range for rows that sum slightly above one
        @test mean_level([0.0, 1.0], [0.0, 1.0 + 9e-10]) <= 1.0
        @test prob_at_most([0.0, 1.0], [0.5 + 4e-10, 0.5 + 4e-10], 1.0) <= 1.0
        # lexicographic keeps the keys' own type: no rounding through Float64
        x = big(1) // big(10)^400
        @test lexicographic([x, 2x], [big(0) // 1, big(-1) // 1]) == [1, 2]
        # the conformal condition at the float boundary: eps = fl(2/3) < 2/3
        th = threshold([[0.1, 0.4, 0.7]], [[1.0, 1.0, 1.0]], 2 / 3)
        @test th.exact_fallback && th.lambda == 1.0 - 0.1 && th.feasible
    end
    @testset "fourth audit: one working type, theorem preconditions, exact risk floor" begin
        Q = Rational{BigInt}
        exact_cvar(l, p, a) = begin
            q = Q.(max.(p, zero(eltype(p))))
            lower_cvar(Q.(l), q ./ sum(q), Q(a))
        end
        # Float64 levels with a Float32 row computed in Float32 and were bounded in Float64
        levels, p = Float64[0.0, 1.0], Float32[0.1, 0.9]
        W = working_type(levels, p, 1.0)
        @test W === Float64
        r = lower_cvar(levels, p, 1.0)
        @test r isa Float64
        @test abs(Q(r) - exact_cvar(levels, Float64.(p), 1.0)) <= Q(cvar_rounding_bound(levels, 1.0))
        @test cvar_rounding_bound(levels, 1.0) === cvar_rounding_bound(levels, 1.0, W)
        # every mixture of types, against the exact CVaR of the converted inputs
        types = (Float16, Float32, Float64)
        for TL in (types..., Int), TP in types, TA in types, trial in 1:20
            K = 2 + trial % 9
            l = TL <: Integer ? collect(TL, 0:3:3(K-1)) : TL.(cumsum(rand(K) .+ 0.25))
            w = rand(K) .^ 3
            p = TP.(w ./ sum(w))
            a = TA(rand() * 0.9 + 0.05)
            W = working_type(l, p, a)
            r = try
                lower_cvar(l, p, a)
            catch e
                e isa ArgumentError || rethrow()
                continue  # a row that no longer sums to one within the tolerance of W
            end
            @test r isa W
            exact = exact_cvar(W.(l), W.(p), W(a))
            @test abs(Q(r) - exact) <= Q(cvar_rounding_bound(l, a, W))
        end
        # 3Ku < 1 fails in Float16 from K = 683: the bound is then the spread, never negative
        l16 = Float16.(0:699)
        b = cvar_rounding_bound(l16, Float16(1))
        @test b === Float16(699)
        p16 = fill(Float16(1 / 700), 700)
        @test abs(Q(lower_cvar(l16, p16, Float16(1))) - exact_cvar(l16, p16, Float16(1))) <= Q(b)
        @test cvar_rounding_bound(Float16.(0:681), Float16(1)) > 0
        # levels and α are checked after the conversion to the working type
        @test_throws ArgumentError lower_cvar([2^53, 2^53 + 1], [0.5, 0.5], 0.5)
        @test_throws ArgumentError lower_cvar(Float16[0, 1], Float16[0.5, 0.5], 1 // 10^18)
        # BigFloat: the bound, rounded upwards, holds at a low precision too
        setprecision(BigFloat, 20) do
            for c in CVAR
                l, p, a = BigFloat.(c.levels), BigFloat.(c.probs), BigFloat(c.alpha)
                r = try
                    lower_cvar(l, p, a)
                catch e
                    e isa ArgumentError || rethrow()
                    continue
                end
                @test abs(Q(r) - exact_cvar(l, p, a)) <= Q(cvar_rounding_bound(l, a))
            end
        end
        # n + 1 overflowed in Int; the difference is now exact and rounded once
        @test risk_floor(0.5, typemax(Int), 1e-20) === -2.068404344971009e-19
        @test risk_floor(0.5, typemax(UInt64), 1e-20) === -9.842021724855045e-20
        @test risk_floor(1 // 2, typemax(Int), 1 // 4) == 1 // 4 - 2 // (big(typemax(Int)) + 1)
        @test risk_floor(0.2, big(10)^400, 0.25) === 0.2
        @test risk_floor(0.5, 9, 0.5) === 0.5 - 2 / 10
    end
    @testset "fifth audit: calibration and keep use the same scores" begin
        # a Float64 score of 0.9 was stored in the Float32 of the first user and rounded down,
        # so the threshold fell below it and keep then kept a candidate the exact condition
        # excludes
        p_bad, y_bad = (Float32[0.5], Float64[0.1]), ([0], [1])
        th = threshold(p_bad, y_bad, 0.5)
        @test th.lambda === 0.9
        @test keep(p_bad[2], th.lambda) == [false]
        @test exposure(collect(p_bad), collect(y_bad), th.lambda) == [0.0, 0.0]
        # the inflated risk at the returned threshold meets the target, in exact arithmetic
        n = 2
        loss = exposure(collect(p_bad), collect(y_bad), th.lambda)
        @test Rational{BigInt}(n) / (n + 1) * sum(Rational{BigInt}.(loss)) / n + 1 // (n + 1) <= Rational{BigInt}(0.5)
        # every mixture of types gives the threshold of the scores computed in each user's type
        for T1 in (Float16, Float32, Float64), T2 in (Float16, Float32, Float64), trial in 1:30
            q1, q2 = T1.(rand(3)), T2.(rand(4))
            y1, y2 = rand(0:1, 3), rand(0:1, 4)
            # a tuple keeps each user's type; a vector literal would convert both to one type
            th = threshold((q1, q2), (y1, y2), 0.6)
            s1, s2 = Rational{BigInt}.(1 .- q1), Rational{BigInt}.(1 .- q2)  # in each user's type
            ref = threshold([1 .- s1, 1 .- s2], [y1, y2], 0.6)
            @test Rational{BigInt}(th.lambda) == ref.lambda
            @test th.feasible == ref.feasible
        end
        # empty candidate sets follow the specification: no calibration, an empty mask
        @test_throws ArgumentError threshold(Vector{Float64}[], Vector{Float64}[], 0.5)
        @test_throws ArgumentError threshold([Float64[]], [Float64[]], 0.5)
        @test_throws ArgumentError exposure([Float64[]], [Float64[]], 0.5)
        @test keep(Float64[], 0.5) == Bool[]
        # a score that the common type cannot hold is refused, not rounded
        @test_throws ArgumentError threshold(([1 // 3], [0.5]), ([1], [1]), 0.5)
    end
    @testset "risk floor against the shared vectors" begin
        for c in RISK_FLOOR
            @test risk_floor(c.r0, c.n, c.epsilon) === c.value
            @test risk_floor(c.r0, c.n, c.epsilon; certified = true) === c.certified
        end
    end
    @testset "the certified risk floor is the largest float not above the exact bound" begin
        Q = Rational{BigInt}
        for T in (Float16, Float32, Float64), n in (1, 2, 6, 9, 99, 100, 1000), e in (0.05, 0.1, 0.2, 0.3)
            ε, r0 = T(e), one(T)
            exact = min(Q(r0), Q(ε) - 2 // (big(n) + 1))
            low = risk_floor(r0, n, ε; certified = true)
            @test low isa T
            @test Q(low) <= exact < Q(nextfloat(low))
            @test risk_floor(r0, n, ε) in (low, nextfloat(low))
        end
        for bits in (11, 53, 256)
            setprecision(BigFloat, bits) do
                ε = BigFloat(1) / 5
                exact = Q(ε) - 2 // big(101)
                low = risk_floor(1.0, 100, ε; certified = true)
                @test low isa BigFloat
                @test Q(low) <= exact < Q(nextfloat(low))
            end
        end
        @test risk_floor(1.0, 3, 0.5; certified = true) === 0.0
        @test risk_floor(1, 9, 1 // 2; certified = true) == 3 // 10  # exact types are exact
        @test_throws ArgumentError risk_floor(0.5, 0, 0.1; certified = true)
    end
    @testset "a certain dislike is not kept at strictness 0" begin
        p, y = [[1.0] for _ in 1:100], [[1.0] for _ in 1:100]
        @test exposure(p, y, 0.0) == zeros(100)
        @test lambda_hat(p, y, 0.1) == 0.0
        @test risk_floor(0.0, 100, 0.1) == 0.0
        @test risk_floor(1.0, 100, 0.1) > 0.08  # the loss of recommending every candidate
    end
    @testset "the order gap does not overflow" begin
        # formed in the arguments' own type, 2error would wrap around at the ends of their range
        for T in (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Int128, UInt128)
            @test cvar_order_gap(typemax(T), 1) === 2 * Float64(typemax(T))
            @test cvar_order_gap(typemax(T), 0.5) === 4 * Float64(typemax(T))
            @test cvar_order_gap(typemax(T), true) > 0
        end
        @test cvar_order_gap(Float16(40000), 1.0) === 80000.0
        @test cvar_order_gap(floatmax(Float32), 0.5) === 4 * Float64(floatmax(Float32))
        @test cvar_order_gap(0.1, 0.5) === 0.4
        @test cvar_order_gap(Float32(0.25), Float32(0.5)) === 1.0f0
        @test cvar_order_gap(Inf, 0.5) === Inf
        big_ratio = cvar_order_gap(typemax(Int64) // 1, 1 // 3)
        @test big_ratio == 6 * big(typemax(Int64))
        @test cvar_order_gap(1 // 3, 1 // 7) == 14 // 3
        @test_throws ArgumentError cvar_order_gap(typemin(Int64), 1)
        @test_throws ArgumentError cvar_order_gap(1, 2)
        @test_throws ArgumentError cvar_order_gap(1, 0)
    end
    @testset "working types below Float16 precision are refused" begin
        # at 8 bits the tolerance of 256 ulps is 2, so a row of zeros would pass the sum check
        # and be divided by its zero mass
        for bits in (2, 8, 10)
            setprecision(BigFloat, bits) do
                z, h, o = BigFloat[0, 0], BigFloat[0.5, 0.5], BigFloat(1)
                v = BigFloat[0, 1]
                @test_throws ArgumentError lower_cvar(v, z, o)
                @test_throws ArgumentError lower_cvar(v, h, o)
                @test_throws ArgumentError lower_cvar_variational(v, h, o)
                @test_throws ArgumentError mean_level(v, h)
                @test_throws ArgumentError prob_at_most(v, h, BigFloat(0))
                @test_throws ArgumentError wasserstein1(v, h, h)
                @test_throws ArgumentError lower_cvar([0.0, 1.0], [0.5, 0.5], o)  # W is BigFloat
            end
        end
        # 11 bits, the precision of Float16, is accepted and refuses the row of zeros
        setprecision(BigFloat, 11) do
            v, h = BigFloat[0, 1], BigFloat[0.5, 0.5]
            @test lower_cvar(v, h, BigFloat(1)) == BigFloat(0.5)
            @test mean_level(v, h) == BigFloat(0.5)
            @test_throws ArgumentError lower_cvar(v, BigFloat[0, 0], BigFloat(1))
        end
        @test lower_cvar(Float16[0, 1], Float16[0.5, 0.5], Float16(1)) == Float16(0.5)
        @test_throws ArgumentError lower_cvar(Float16[0, 1], Float16[0, 0], Float16(1))
        # exact types have no tolerance, so a row of zeros is refused
        @test_throws ArgumentError lower_cvar([0 // 1, 1 // 1], [0 // 1, 0 // 1], 1 // 1)
    end

    @testset "boundary case and errors" begin
        @test lambda_hat([[0.2, 0.7], [0.4, 0.1]], [[0.0, 0.0], [0.0, 0.0]], 0.5) == 0.0
        @test risk_floor(0.0, 100, 0.1) == 0.0
        @test risk_floor(1 // 2, 9, 1 // 2) == 3 // 10
        @test_throws ArgumentError risk_floor(0.0, 0, 0.1)
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.6], 0.2)
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.5], 0.0)
        @test_throws ArgumentError lambda_hat([[0.2]], [[1.0]], 1.0)
    end
end

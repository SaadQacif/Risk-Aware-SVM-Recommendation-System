using Test
using TailSVM

include("vectors.jl")

@testset "TailSVM" begin
    @testset "CVaR against exact values" begin
        for c in CVAR
            @test isapprox(lower_cvar(c.levels, c.probs, c.alpha), c.value; atol = 1e-9)
            @test isapprox(lower_cvar_variational(c.levels, c.probs, c.alpha), c.value; atol = 1e-9)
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
    @testset "conformal threshold matches Python" begin
        for c in CRC
            @test lambda_hat(c.p_bad, c.y_bad, c.epsilon) == c.lambda
        end
    end
    @testset "lexicographic ranks match Python" begin
        for c in LEX
            @test lexicographic(c.primary, c.secondary) == c.rank
        end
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
                @test abs(v - c.exact.value) <= big(10)^-60 * (1 + abs(c.exact.value))
            end
        end
        for c in CVAR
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
    end
    @testset "boundary case and errors" begin
        @test lambda_hat([[0.2, 0.7], [0.4, 0.1]], [[0.0, 0.0], [0.0, 0.0]], 0.5) == 0.0
        @test risk_floor(0.0, 100, 0.1) == 0.0
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.6], 0.2)
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.5], 0.0)
        @test_throws ArgumentError lambda_hat([[0.2]], [[1.0]], 1.0)
    end
end

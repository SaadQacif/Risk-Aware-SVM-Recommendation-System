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
    @testset "boundary case and errors" begin
        @test lambda_hat([[0.2, 0.7], [0.4, 0.1]], [[0.0, 0.0], [0.0, 0.0]], 0.5) == 0.0
        @test risk_floor(0.0, 100, 0.1) == 0.0
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.6], 0.2)
        @test_throws ArgumentError lower_cvar([1.0, 2.0], [0.5, 0.5], 0.0)
        @test_throws ArgumentError lambda_hat([[0.2]], [[1.0]], 1.0)
    end
end

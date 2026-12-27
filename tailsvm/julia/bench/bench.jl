# Latency and allocations of the Julia core, for the workloads of rust/benches/risk.rs.
# Usage: julia --project=tailsvm/julia/bench -e 'using Pkg; Pkg.instantiate()' and then
#        julia --project=tailsvm/julia/bench tailsvm/julia/bench/bench.jl
using BenchmarkTools, Random, TailSVM

levels = collect(1.0:5.0)
rng = Xoshiro(0)
rows(n) = [(w = rand(rng, 5) .+ 1e-3; w ./ sum(w)) for _ in 1:n]

one_row = rows(1)[1]
b = @benchmark lower_cvar($levels, $one_row, 0.2)
println("lower_cvar one row: ", round(median(b).time; digits = 1), " ns, ",
        median(b).allocs, " allocations")
for T in (Float32, BigFloat, Rational{BigInt})
    l, p, a = T.(levels), T.(one_row ./ sum(one_row)), T(1 // 5)
    T === Rational{BigInt} && (p = rationalize.(BigInt, one_row; tol = 1e-12); p ./= sum(p))
    bt = @benchmark lower_cvar($l, $p, $a)
    println("  with ", T, ": ", round(median(bt).time; digits = 1), " ns")
end
for n in (1_000, 100_000)
    batch = rows(n)
    out = zeros(n)
    bn = @benchmark map!(p -> lower_cvar($levels, p, 0.2), $out, $batch)
    t = median(bn).time
    println("lower_cvar batch $n: ", round(t / 1e6; digits = 3), " ms, ",
            round(n / t * 1e3; digits = 1), " M rows/s, ", median(bn).allocs, " allocations")
end

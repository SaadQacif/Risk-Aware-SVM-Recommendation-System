# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

# Latency distributions and allocations of the Julia core, for the workloads of
# rust/benches/latency.rs. BenchmarkTools warms up, sizes the evaluations per sample and
# records every sample; we report the median, the 95th and 99th percentiles, the allocations
# and the bytes of one call.
# Usage: julia --project=tailsvm/julia/bench -e 'using Pkg; Pkg.instantiate()' and then
#        julia --project=tailsvm/julia/bench tailsvm/julia/bench/bench.jl
using BenchmarkTools, Random, Statistics, TailSVM

function report(name, b)
    t = sort(b.times)  # nanoseconds per call
    q(p) = quantile(t, p)
    show_t(x) = x < 1e3 ? "$(round(x; digits = 1)) ns" :
                x < 1e6 ? "$(round(x / 1e3; digits = 2)) µs" : "$(round(x / 1e6; digits = 3)) ms"
    println("| $name | $(show_t(q(0.5))) | $(show_t(q(0.95))) | $(show_t(q(0.99))) | ",
            "$(b.allocs) | $(b.memory) B | $(length(t)) |")
end

println("Julia ", VERSION, ", ", Sys.CPU_NAME, ", ", Sys.CPU_THREADS, " logical CPUs, ",
        Sys.KERNEL, ", threads ", Threads.nthreads())
println()
println("| workload | median | p95 | p99 | allocations | bytes | samples |")
println("| --- | --- | --- | --- | --- | --- | --- |")

levels = collect(1.0:5.0)
rng = Xoshiro(0)
rows(n) = [(w = rand(rng, 5) .+ 1e-3; w ./ sum(w)) for _ in 1:n]

one_row = rows(1)[1]
report("lower_cvar, 1 distribution, Float64", @benchmark lower_cvar($levels, $one_row, 0.2))
report("cvar_rounding_bound, 5 levels", @benchmark cvar_rounding_bound($levels, 0.2))
for T in (Float32, BigFloat, Rational{BigInt})
    l, p, a = T.(levels), T.(one_row), T(1 // 5)
    T === Rational{BigInt} && (p = rationalize.(BigInt, one_row; tol = 1e-12); p ./= sum(p))
    report("lower_cvar, 1 distribution, $T", @benchmark lower_cvar($l, $p, $a))
end
for n in (1_000, 100_000)
    batch = rows(n)
    out = zeros(n)
    report("lower_cvar over $n distributions",
           @benchmark map!(p -> lower_cvar($levels, p, 0.2), $out, $batch))
end
n = 10_000
P = rows(n)
Y = [Float64.([(i * 7 + j * 3) % 4 == 0 for j in 0:4]) for i in 0:n-1]
report("conformal threshold, 10000 users, 50000 candidates",
       @benchmark threshold($P, $Y, 0.1) samples = 200)

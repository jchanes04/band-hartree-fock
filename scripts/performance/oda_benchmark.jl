# julia --project=. scripts/performance/oda_benchmark.jl
if !isdefined(@__MODULE__, :HFBenchmarkHelpers)
    include("benchmark_helpers.jl")
end

module ODABenchmark

using ..HFBenchmarkHelpers
using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using LinearAlgebra

# Compare complete ODA loops with cached or recomputed interaction responses.
function run(; layers::Integer = 20, states::Integer = 16, repeats::Integer = 3)
    problem = benchmark_problem(layers, states)
    print_environment("ODA: three forced updates", problem)
    cached = ODAMethod(filling_frac = 0.5, temperature = 0.03, max_iter = 3, termwise_tol = -1)
    recomputed = ODAMethod(
        filling_frac = 0.5, temperature = 0.03, max_iter = 3, termwise_tol = -1,
        projection = ρ -> ρ
    )
    cached_result = HartreeFock.run_ODA(problem, cached; store_ρs = true, logging = false)
    recomputed_result = HartreeFock.run_ODA(problem, recomputed; store_ρs = true, logging = false)
    @assert maximum(norm(left - right) for (left, right) in
        zip(cached_result.ρ_trace, recomputed_result.ρ_trace)) < 1e-9

    measure("ODA, three cached updates", () -> HartreeFock.run_ODA(problem, cached; logging = false); repeats)
    measure("ODA, three recomputed updates", () -> HartreeFock.run_ODA(problem, recomputed; logging = false); repeats)
end

end

# Including the script defines its benchmark without running it; tests call it explicitly.
if abspath(PROGRAM_FILE) == @__FILE__
    ODABenchmark.run()
end

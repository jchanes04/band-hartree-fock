# julia --project=. scripts/performance/scf_benchmark.jl
if !isdefined(@__MODULE__, :HFBenchmarkHelpers)
    include("benchmark_helpers.jl")
end

module SCFBenchmark

using ..HFBenchmarkHelpers
using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock

# Benchmark three complete SCF updates with linear density mixing.
function run(; layers::Integer = 20, states::Integer = 16, repeats::Integer = 3)
    problem = benchmark_problem(layers, states)
    print_environment("SCF: three forced updates", problem)
    # Warm the bare bands before timing solves, matching the ODA and DIIS benchmarks.
    get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.03)
    method = NaiveSCF(filling_frac = 0.5, temperature = 0.03, max_iter = 3, termwise_tol = -1)
    measure("SCF, three updates", () -> naive_SCF(problem, method; logging = false); repeats)
end

end

# Including the script defines its benchmark without running it; tests call it explicitly.
if abspath(PROGRAM_FILE) == @__FILE__
    SCFBenchmark.run()
end

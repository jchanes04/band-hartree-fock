# julia --project=. scripts/performance/general_benchmark.jl
if !isdefined(@__MODULE__, :HFBenchmarkHelpers)
    include("benchmark_helpers.jl")
end

module GeneralBenchmark

using ..HFBenchmarkHelpers
using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using LinearAlgebra

# Benchmark shared interaction workspaces and noninteracting initialization.
function run(; layers::Integer = 20, states::Integer = 16, repeats::Integer = 3)
    problem = benchmark_problem(layers, states)
    print_environment("General: Fock workspaces and initialization", problem)
    workspace = Utils.interaction_workspace(problem)
    ρ = get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.03)
    reference = reference_fock(problem, ρ)
    @assert norm(compute_fock_tensor(problem, ρ; workspace) - reference)/max(norm(reference), 1.0) < 1e-12

    measure("Fock, standalone", () -> compute_fock_tensor(problem, ρ); repeats)
    measure("Fock, reused workspace", () -> compute_fock_tensor(problem, ρ; workspace); repeats)
    measure("initial density, uncached bands", () -> begin
        problem.cache.noninteracting_bands = nothing
        get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.03)
    end; repeats)
    measure("initial density, cached bands",
        () -> get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.03); repeats)
end

end

# Including the script defines its benchmark without running it; tests call it explicitly.
if abspath(PROGRAM_FILE) == @__FILE__
    GeneralBenchmark.run()
end

using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using Test, LinearAlgebra, ITensors, StaticArrays, Random

Random.seed!(712)

include("helpers.jl")
include("interaction_scaling.jl")
include("reference_iteration.jl")
include("tensor_kernels.jl")
include("orbital_interactions.jl")
include("density_stability.jl")
include("iteration.jl")
include("oda.jl")
include("diis.jl")
include("scf.jl")
include("reference_density.jl")
include("analysis.jl")
include("plotting.jl")
include("plotting_diagnostics.jl")
include("public_api.jl")
include("noninteracting_cache.jl")
include("energy.jl")

if "--benchmark" in ARGS || "--orbital-interaction-benchmark" in ARGS
    include(joinpath(@__DIR__, "..", "scripts", "performance", "orbital_interaction_benchmark.jl"))
    OrbitalInteractionBenchmark.run()
end

if "--benchmark" in ARGS || "--general-benchmark" in ARGS
    include(joinpath(@__DIR__, "..", "scripts", "performance", "general_benchmark.jl"))
    GeneralBenchmark.run()
end

if "--benchmark" in ARGS || "--oda-benchmark" in ARGS
    include(joinpath(@__DIR__, "..", "scripts", "performance", "oda_benchmark.jl"))
    ODABenchmark.run()
end

if "--benchmark" in ARGS || "--diis-benchmark" in ARGS || "--scf-diis-benchmark" in ARGS
    include(joinpath(@__DIR__, "..", "scripts", "performance", "diis_benchmark.jl"))
    DIISBenchmark.run()
end

if "--benchmark" in ARGS || "--scf-benchmark" in ARGS || "--scf-diis-benchmark" in ARGS
    include(joinpath(@__DIR__, "..", "scripts", "performance", "scf_benchmark.jl"))
    SCFBenchmark.run()
end

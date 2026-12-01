ENV["GKSwstype"] = "100" # Render plots without a display in local runs and CI.

using Test, LinearAlgebra, Random, ITensors, StaticArrays
using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using BandHartreeFock.Analysis, BandHartreeFock.OrderParameters

Random.seed!(712)
BLAS.set_num_threads(1)
include("helpers.jl")

@testset "BandHartreeFock" begin
    include("models.jl")
    include("interactions.jl")
    include("hf_formulas.jl")
    include("solvers.jl")
    include("analysis.jl")
    include("observables_io.jl")
    include("plotting.jl")
end

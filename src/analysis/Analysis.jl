module Analysis

using ITensors, LinearAlgebra, StaticArrays
using LazySets: convex_hull
import NaturalNeighbours
using ..BandHartreeFock: HFProblem, ParallelogramGrid, TriangularGrid,
    UniformMomentum, FoldedMomentum, NoInteraction
using ..Utils
using ..HartreeFock: SolverSettings, get_interacting_bands

include("interface.jl")

include("band_selection.jl")
include("band_data.jl")
include("berry_curvature.jl")
include("chern.jl")

export compute_berry_curvature, compute_chern_number, BandSelection, FixedBandSelection

end # module

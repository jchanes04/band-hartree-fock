module Analysis

using ITensors, LinearAlgebra, StaticArrays
using LazySets: convex_hull
import NaturalNeighbours
using ..BandHartreeFock: HFProblem, ParallelogramGrid, TriangularGrid,
    UniformMomentum, FoldedMomentum, NoInteraction, AbstractFullTensor,
    FullTensor, HFResult
using ..Utils
import ..HartreeFock
using ..HartreeFock: SolverSettings, get_interacting_bands, get_interacting_result

include("interface.jl")

include("band_selection.jl")
include("band_data.jl")
include("berry_curvature.jl")
include("chern.jl")
include("energy.jl")

export compute_berry_curvature, compute_chern_number, compute_energy,
    compute_free_energy, BandSelection, FixedBandSelection

end # module

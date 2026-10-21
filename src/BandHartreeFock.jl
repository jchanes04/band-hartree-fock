module BandHartreeFock

include("interface.jl")

include("problem.jl")
include("caching.jl")
include("utils/Utils.jl")
include("order_parameters/OrderParameters.jl")
include("hartree_fock/HartreeFock.jl")
include("analysis/Analysis.jl")
include("plotting/Plotting.jl")
# include("hartreeFock.jl")

export
    ProblemSettings,
    HFProblem,
    CentralInteraction,
    MomentumConservingInteraction,
    OrbitalInteraction,
    NoInteraction,
    NoHartree,
    NeutralizingBackground,
    FullHartree,
    UniformMomentum,
    FoldedMomentum,
    ContinuumDomain,
    LatticeBZ,
    OrderParameter,
    FullTensor,
    FullFoldedTensor,
    remove_interacting_cache_entry!

end # module

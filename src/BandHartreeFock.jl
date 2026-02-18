module BandHartreeFock

include("interface.jl")

include("problem.jl")
include("caching.jl")
include("utils/Utils.jl")
include("hartree_fock/HartreeFock.jl")
include("order_parameters/OrderParameters.jl")
include("analysis/Analysis.jl")
include("plotting/Plotting.jl")
# include("hartreeFock.jl")

export
    ProblemSettings,
    HFProblem,
    CentralInteraction,
    NoInteraction,
    NoHartree,
    NeutralizingBackground,
    FullHartree,
    UniformMomentum,
    FoldedMomentum,
    ContinuumDomain,
    LatticeBZ

end # module

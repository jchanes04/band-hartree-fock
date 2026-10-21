module HartreeFock

using ..BandHartreeFock
using ..BandHartreeFock:
    CentralInteraction,
    MomentumConservingInteraction,
    RealMomentumInteraction,
    HFProblem,
    HFResult,
    FullTensor,
    FullFoldedTensor,
    MomentumGrid,
    AbstractInteraction,
    FoldedMomentum,
    UniformMomentum,
    HartreeTreatment,
    AbstractFullTensor
import ..Utils
import ..OrderParameters

include("interface.jl")

include("method.jl")
include("preload.jl")
include("iteration.jl")
include("scf.jl")
include("ODA.jl")
include("DIIS.jl")
include("wrapper.jl")

export
    naive_SCF,
    get_interacting_result,
    get_interacting_state,
    get_interacting_bands,
    preload_result,
    replace_ρ_indices_by_tag,
    NaiveSCF,
    ODAMethod,
    DIISMethod,
    FetchPreload,
    HFMethod,
    SolverSettings,
    OrderParameter

end # module

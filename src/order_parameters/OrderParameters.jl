module OrderParameters
    
using ..BandHartreeFock
using ..BandHartreeFock: HFProblem,
    MomentumGrid,
    TriangularGrid,
    AbstractInteraction,
    HartreeTreatment,
    UniformMomentum,
    ProblemSettings,
    OrderParameter,
    HFResult
import ..Utils

include("interface.jl")

include("operators.jl")
include("wrapper.jl")
include("helpers.jl")
include("symmetry.jl")

export construct_scalar_order_parameter,
    OperatorOrderParameter,
    construct_symmetry_order_parameter,
    SymmetryOrderParameter,
    OrderParameterList,
    find_op_by_key,
    find_op_trace,
    create_C3_rotation,
    create_C6_rotation

end # module
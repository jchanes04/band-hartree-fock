module OrderParameters
    
using ..BandHartreeFock
using ..BandHartreeFock: HFProblem, MomentumGrid, AbstractInteraction, HartreeTreatment, UniformMomentum, ProblemSettings, OrderParameter, HFResult
import ..Utils

include("interface.jl")

include("operators.jl")
include("wrapper.jl")
include("helpers.jl")

export construct_scalar_order_parameter, OperatorOrderParameter, OrderParameterList, find_op_by_key, find_op_trace

end # module
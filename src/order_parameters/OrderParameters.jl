module OrderParameters
    
using ..BandHartreeFock
using ..BandHartreeFock: HFProblem, MomentumGrid, AbstractInteraction, HartreeTreatment, UniformMomentum, ProblemSettings
import ..Utils

abstract type OrderParameter end

include("interface.jl")

include("operators.jl")
include("wrapper.jl")

export construct_scalar_order_parameter

end # module
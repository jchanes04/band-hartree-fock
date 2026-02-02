module OrderParameters
    
using ..BandHartreeFock
using ..BandHartreeFock: HFProblem
import ..Utils

abstract type OrderParameter end

include("interface.jl")

include("operators.jl")

export construct_scalar_order_parameter

end # module
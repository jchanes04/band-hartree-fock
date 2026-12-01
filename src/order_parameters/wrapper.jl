using .Utils

function construct_scalar_order_parameter(operator::ITensor; key::Union{Symbol, Nothing} = nothing)
    return OperatorOrderParameter(operator, key)
end

function construct_scalar_order_parameter(
    settings::ProblemSettings, operator::ITensor;
    key::Union{Symbol, Nothing} = nothing
)
    rows = Tuple(values(settings.iorbs))
    issetequal(inds(operator), (rows..., prime.(rows)...)) ||
        throw(ArgumentError("The operator must act on the problem's orbital indices."))
    return OperatorOrderParameter(operator, key)
end

function construct_symmetry_order_parameter(transformation::Base.Callable, orbital_operator::ITensor, key::Union{Symbol, Nothing} = nothing)
    return SymmetryOrderParameter(transformation, orbital_operator, key)
end

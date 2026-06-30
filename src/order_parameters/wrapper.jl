using .Utils

function construct_scalar_order_parameter(operator::ITensor; key::Union{Symbol, Nothing} = nothing)
    return OperatorOrderParameter(operator, key)
end

function construct_scalar_order_parameter(
    settings::ProblemSettings, operator::ITensor;
    key::Union{Symbol, Nothing} = nothing
)
    momentum_indices = get_momentum_indices(settings.momentum_grid)

    filled_operator = operator
    if length(commoninds(operator, momentum_indices)) !== length(momentum_indices)
        if length(commoninds(operator, momentum_indices)) === 0
            ones_k = ITensor(Float64, momentum_indices...)
            fill!(ones_k, 1.0)
            filled_operator *= ones_k
        else
            throw(ErrorException("Operator tensor contains a partial set of momentum indices"))
        end
    end

    return OperatorOrderParameter(filled_operator, key)
end

function construct_symmetry_order_parameter(transformation::Base.Callable, orbital_operator::ITensor, key::Union{Symbol, Nothing} = nothing)
    return SymmetryOrderParameter(transformation, orbital_operator, key)
end
struct OrderParameterList
    # heterogeneous container
    ops::Vector{OrderParameter}
end

OrderParameterList(ops::AbstractVector) = OrderParameterList(OrderParameter[ops...])

Base.iterate(ops::OrderParameterList) = iterate(ops.ops)
Base.iterate(ops::OrderParameterList, state) = iterate(ops.ops, state)
Base.length(ops::OrderParameterList) = length(ops.ops)
Base.getindex(ops::OrderParameterList, i) = ops.ops[i]

function find_op_by_key(result::HFResult, key::Symbol)
    function f(op)
        return op.key == key
    end
    return findfirst(f, collect(result.order_params))
end

function find_op_trace(result::HFResult, key::Symbol)
    if result.order_params === nothing
        return nothing
    end

    index = nothing
    ops = result.order_params
    for i in eachindex(ops)
        if ops[i].key == key
            index = i
            break
        end
    end

    if index === nothing || result.order_param_trace === nothing
        return nothing
    end

    return result.order_param_trace[index, :]
end
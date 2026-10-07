using ..BandHartreeFock: HFResult
using .OrderParameters: find_op_trace

function _plot_order_trace(trace, name;
    plot_kwargs::NamedTuple = NamedTuple(), is_real::Bool = true)
    values = is_real ? real.(trace) : trace
    return plot(values; merge((title = "Order Parameter $name Trace",
        xlabel = "Trace Index", ylabel = "Order Parameter Value"), plot_kwargs)...)
end

function plot_order_param_trace(result::HFResult, key::Symbol; kwargs...)
    trace = find_op_trace(result, key)
    trace === nothing && throw(ArgumentError(
        "No trace found for $key. Save the order parameter in the solver."))
    return _plot_order_trace(trace, key; kwargs...)
end

function plot_order_param_trace(result::HFResult, index::Int; kwargs...)
    result.order_params === nothing && throw(ArgumentError("No order parameters were saved."))
    result.order_param_trace === nothing && throw(ArgumentError("No order parameter trace was saved."))
    checkbounds(result.order_params, index)
    op = result.order_params[index]
    name = hasproperty(op, :key) && op.key !== nothing ? op.key : index
    return _plot_order_trace(result.order_param_trace[index, :], name; kwargs...)
end

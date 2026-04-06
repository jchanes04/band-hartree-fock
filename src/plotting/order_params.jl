using Plots, ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: memoize_field!, AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, HFResult
using .HartreeFock: SolverSettings
using .OrderParameters

function plot_order_param_trace(
    result::HFResult, key::Symbol;
    plot_kwargs::NamedTuple = NamedTuple(),
    is_real::Bool = true
)
    trace = find_op_trace(result, key)

    if trace === nothing
        throw(ErrorException("No trace found. Make sure to pass order parameters to save into the solver."))
    end

    if is_real
        trace = real.(trace)
    end

    plot_result = plot(
        trace;
        title="Order Parameter $(key) Trace",
        xlabel="Trace Index",
        ylabel="Order Parameter Value",
        plot_kwargs...
    )

    return plot_result
end

function plot_order_param_trace(result::HFResult, index::Int)
    op = result.order_params[index]
    trace = result.order_param_trace[index]

    if is_real
        trace = real.(trace)
    end

    plot_result = plot(
        trace;
        title="Order Parameter $(String(op.key)) Trace",
        plot_kwargs...
    )

    return plot_result
end
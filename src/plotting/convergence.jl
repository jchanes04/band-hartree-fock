using Plots, ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: memoize_field!, AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, HFResult
using .HartreeFock: SolverSettings
using .OrderParameters

function plot_error_trace(result::HFResult; plot_kwargs::NamedTuple = NamedTuple())
    plot_result = plot(
        result.errors,
        title="Convergence",
        xlabel="Iteration Progress",
        ylabel="ρ Step Size",
        yaxis=:log10,
        plot_kwargs...
    )

    return plot_result
end
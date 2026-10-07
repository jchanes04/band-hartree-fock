using ..BandHartreeFock: HFResult

function plot_error_trace(result::HFResult; plot_kwargs::NamedTuple = NamedTuple())
    return plot(result.errors; merge((title = "Convergence", xlabel = "Iteration Progress",
        ylabel = "Residual", yaxis = :log10), plot_kwargs)...)
end

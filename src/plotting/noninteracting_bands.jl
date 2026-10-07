# Public noninteracting entry points share rendering with the interacting plots.
function plot_bands_along_grid_slice(problem::HFProblem, axis; kwargs...)
    return _plot_grid_slice(problem, nothing, axis; kwargs...)
end

function plot_bands_along_direction(problem::HFProblem, direction; kwargs...)
    return _plot_direction(problem, nothing, direction; kwargs...)
end

function plot_bands_along_kaxis(problem::HFProblem, kaxis::Int; kwargs...)
    return _plot_kaxis(problem, nothing, kaxis; kwargs...)
end

function plot_bands_along_slice_aligned(problem::HFProblem, ik_slice; kwargs...)
    return _plot_aligned_slice(problem, nothing, ik_slice; kwargs...)
end

function plot_3d_band_structure(problem::HFProblem; kwargs...)
    return _plot_surface(problem, nothing; kwargs...)
end

plot_3d_band_structure_orthog(problem::HFProblem; kwargs...) =
    _plot_surface(problem, nothing; unfolded = true, kwargs...)

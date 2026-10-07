# Solver settings choose the spectrum; the geometry and rendering are shared.
function plot_bands_along_grid_slice(problem::HFProblem, settings::SolverSettings, axis; kwargs...)
    return _plot_grid_slice(problem, settings, axis; kwargs...)
end

function plot_bands_along_direction(problem::HFProblem, settings::SolverSettings, direction; kwargs...)
    return _plot_direction(problem, settings, direction; kwargs...)
end

function plot_bands_along_kaxis(problem::HFProblem, settings::SolverSettings, kaxis::Int; kwargs...)
    return _plot_kaxis(problem, settings, kaxis; kwargs...)
end

function plot_bands_along_slice_aligned(problem::HFProblem, settings::SolverSettings, ik_slice; kwargs...)
    return _plot_aligned_slice(problem, settings, ik_slice; kwargs...)
end

function plot_3d_band_structure(problem::HFProblem, settings::SolverSettings; kwargs...)
    return _plot_surface(problem, settings; kwargs...)
end

plot_3d_band_structure_orthog(problem::HFProblem, settings::SolverSettings; kwargs...) =
    _plot_surface(problem, settings; unfolded = true, kwargs...)

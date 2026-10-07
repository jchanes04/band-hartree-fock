plot_bands_along_grid_slice_unfolded(problem::HFProblem, settings::SolverSettings, axis; kwargs...) =
    _plot_grid_slice(problem, settings, axis; unfolded = true, kwargs...)
plot_bands_along_grid_slice_reduced(problem::HFProblem, settings::SolverSettings, axis; kwargs...) =
    _plot_grid_slice(problem, settings, axis; unfolded = false, kwargs...)
plot_bands_along_direction_unfolded(problem::HFProblem, settings::SolverSettings, direction; kwargs...) =
    _plot_direction(problem, settings, direction; unfolded = true, kwargs...)
plot_bands_along_direction_reduced(problem::HFProblem, settings::SolverSettings, direction; kwargs...) =
    _plot_direction(problem, settings, direction; unfolded = false, kwargs...)
plot_3d_band_structure_unfolded(problem::HFProblem, settings::SolverSettings; kwargs...) =
    _plot_surface(problem, settings; unfolded = true, kwargs...)
plot_3d_band_structure_reduced(problem::HFProblem, settings::SolverSettings; kwargs...) =
    _plot_surface(problem, settings; unfolded = false, kwargs...)
plot_3d_band_structure_folded(problem::HFProblem, settings::SolverSettings; kwargs...) =
    plot_3d_band_structure_reduced(problem, settings; kwargs...)

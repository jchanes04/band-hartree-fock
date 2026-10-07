# Keep the existing reduced/unfolded helper names as explicit display wrappers.
plot_bands_along_grid_slice_unfolded(problem::HFProblem, axis; kwargs...) =
    _plot_grid_slice(problem, nothing, axis; unfolded = true, kwargs...)
plot_bands_along_grid_slice_reduced(problem::HFProblem, axis; kwargs...) =
    _plot_grid_slice(problem, nothing, axis; unfolded = false, kwargs...)
plot_bands_along_direction_unfolded(problem::HFProblem, direction; kwargs...) =
    _plot_direction(problem, nothing, direction; unfolded = true, kwargs...)
plot_bands_along_direction_reduced(problem::HFProblem, direction; kwargs...) =
    _plot_direction(problem, nothing, direction; unfolded = false, kwargs...)
plot_3d_band_structure_unfolded(problem::HFProblem; kwargs...) =
    _plot_surface(problem, nothing; unfolded = true, kwargs...)
plot_3d_band_structure_reduced(problem::HFProblem; kwargs...) =
    _plot_surface(problem, nothing; unfolded = false, kwargs...)

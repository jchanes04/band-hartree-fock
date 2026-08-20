"""
    plot_bands_along_grid_slice(problem::HFProblem, grid_index::Int; [fixed_index_vals::NTuple{N, Int}], [band_nums::AbstractVector{Int}], [band_color_operator::ITensor], [plot_kwargs::NamedTuple])
    plot_bands_along_grid_slice(problem::HFProblem, grid_index::Int; [band_nums::AbstractVector{Int}], [band_color_operator::ITensor], [plot_kwargs::NamedTuple])

Plots a slice of the energy spectrum aligned with the particular momentum grid used for the problem.

For `ParallelogramGrid` problems, the `grid_index` parameter identifies which direction of the grid is being sliced parallel to. The `fixed_index_vals` parameter fixes values for all other indices that are not being sliced along. If omitted, fixed index values are assumed to be the middle values of their range.

For `TriangularGrid` problems, the `grid_index` parameter identifies which of the 3 slices of the hexagonal grid is plotted. A value of `1` plots at an angle of ``0`` relative to the ``k_x`` axis, a value of `2` plots at an angle of ``π/3`` relative to the ``k_x`` axis, and a value of `3` plots at an angle of ``2π/3`` relative to the ``k_x`` axis.
"""
function plot_bands_along_grid_slice end

function plot_bands_along_kaxis end

function plot_filled_states_plane end

function plot_μ_occupied_states_plane end

function get_plane_scatterpoints end

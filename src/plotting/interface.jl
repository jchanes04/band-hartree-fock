"""
    plot_bands_along_grid_slice(problem::HFProblem, grid_index::Int; [fixed_index_vals::NTuple{N, Int}], [band_nums::AbstractVector{Int}], [band_color_operator::ITensor], [plot_kwargs::NamedTuple])
    plot_bands_along_grid_slice(problem::HFProblem, axis::TriangularAxis; kwargs...)
    plot_bands_along_grid_slice(problem::HFProblem, solver_settings::SolverSettings, axis; kwargs...)

Plots a slice of the energy spectrum aligned with the particular momentum grid used for the problem.

For `ParallelogramGrid` problems, the `grid_index` parameter identifies which direction of the grid is being sliced parallel to. The `fixed_index_vals` parameter fixes values for all other indices that are not being sliced along. If omitted, fixed index values are assumed to be the middle values of their range.

For `TriangularGrid` problems, use `TriangularAxis(VertexAxis, i)` or
`TriangularAxis(EdgeAxis, i)` with `i` in `1:3`. Integer arguments select vertex
axes. All axes include the grid's `offset_angle`.

Folded problems display the RBZ by default; use `unfolded = true` for the
original momentum grid. Interacting unfolded bands carry their spectral weight.
Appearance overrides are supplied in `plot_kwargs`.
"""
function plot_bands_along_grid_slice end

"""
    plot_bands_along_kaxis(problem, [solver_settings,] kaxis::Int; kwargs...)

Plot a Cartesian-axis slice in two dimensions. Accepts `offset`, `band_nums`,
`band_color_operator`, `interpolation_resolution`, `unfolded`, and `plot_kwargs`.
"""
function plot_bands_along_kaxis end

"""
    plot_filled_states_plane(problem, [solver_settings,] filling_frac::Real; kwargs...)

Plot occupied-state opacity at a specified filling fraction. Accepts `band_num`,
positive `T`, `unfolded`, and `plot_kwargs`. Folded eigenstates are counted once
when finding the chemical potential; unfolded opacity includes spectral weight.
"""
function plot_filled_states_plane end

"""
    plot_μ_occupied_states_plane(problem, [solver_settings,] μ::Real; kwargs...)

Plot occupied-state opacity at a specified chemical potential. Accepts
`band_num`, nonnegative `T`, `unfolded`, and `plot_kwargs`.
"""
function plot_μ_occupied_states_plane end

"""
    plot_bands_along_direction(problem, [solver_settings,] direction; kwargs...)

Plot an interpolated 2D slice along a finite nonzero two-component `direction`.
The slice is `k(s) = offset * (dy, -dx) + s * (dx, dy)` for normalized direction.
Accepts the same keywords as [`plot_bands_along_kaxis`](@ref).
"""
function plot_bands_along_direction end

"""
    plot_3d_band_structure(problem, [solver_settings,]; kwargs...)

Plot one energy band over 2D physical momenta. Accepts `band_num`, `unfolded`,
`interpolation_resolution`, `min_weight`, `extrapolate`, and `plot_kwargs`.
Missing ragged bands remain undefined.
"""
function plot_3d_band_structure end

"""
    plot_filled_fermi_surface(problem, [solver_settings,] filling_frac::Real; kwargs...)

Contour band energy at the chemical potential for a filling fraction.
Accepts `band_num`, positive `T`, `unfolded`, and `plot_kwargs`.
"""
function plot_filled_fermi_surface end

"""
    plot_μ_occupied_fermi_surface(problem, [solver_settings,] μ::Real; kwargs...)

Contour band energy at μ on the physical grid. Open contours stay open.
Accepts `band_num`, nonnegative `T`, `unfolded`, and `plot_kwargs`.
"""
function plot_μ_occupied_fermi_surface end

"""
    plot_berry_curvature(problem, [solver_settings,]; kwargs...)

Plot interpolated local Berry flux divided by `2π`. Accepts `band_selection`,
`unfolded`, `interpolation_resolution`, and `plot_kwargs`. Undefined subspace
overlaps remain NaN. RBZ plots do not impose periodic boundary identifications.
"""
function plot_berry_curvature end

"""
    plot_simple_berry_curvature(problem, [solver_settings,]; kwargs...)

Display local Berry flux without interpolation: a grid-index heatmap for
original parallelogram grids, or triangle-centroid colors otherwise.
"""
function plot_simple_berry_curvature end

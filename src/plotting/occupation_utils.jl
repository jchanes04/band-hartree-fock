function _plot_occupancy(problem, solver_settings, μ;
    unfolded::Bool = false, band_num::Int = 1, T::Real = 0.01,
    plot_kwargs::NamedTuple = NamedTuple())
    _check_2d(problem)
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and nonnegative."))
    isnan(μ) && throw(ArgumentError("μ must not be NaN."))
    samples = _band_samples(problem, solver_settings; unfolded)
    _check_bands(samples.energies, [band_num])
    values = [_plot_fermi(E, μ, T) for E in samples.E[:, band_num]] .* samples.W[:, band_num]
    valid = findall(isfinite, values)
    return scatter(first.(samples.points[valid]), last.(samples.points[valid]);
        merge((markeralpha = clamp.(values[valid], 0.0, 1.0), color = :blue,
            legend = false, aspect_ratio = :equal, xlabel = "kₓ", ylabel = "kᵧ",
            title = "Occupied states: band $band_num"), plot_kwargs)...)
end

_plot_fermi(E, μ, T) = isnan(E) ? NaN : T == 0 ? (E < μ ? 1.0 : E > μ ? 0.0 : 0.5) : n_F(E, μ, T)

function _plot_filling_μ(problem, solver_settings, filling_frac; unfolded = false, T = 0.01)
    isfinite(filling_frac) && 0 <= filling_frac <= 1 || throw(ArgumentError("filling_frac must lie in [0, 1]."))
    isfinite(T) && T > 0 || throw(ArgumentError("Filling-based plots require finite positive T; use a μ-based plot for T = 0."))
    reduced = problem.momentum_structure isa FoldedMomentum &&
        (!unfolded || solver_settings !== nothing)
    energies, _ = _plot_spectrum(problem, solver_settings; reduced)
    # Count each eigenstate once, never duplicate folded energies across FBZ sectors.
    return find_μ(energies, filling_frac * sum(length, energies); T)
end

# Use actual physical grid triangles, including skew parallelograms. Drawing
# polylines directly avoids falsely closing open Fermi-surface contours.
function _plot_triangles(problem, samples)
    grid = problem.settings.momentum_grid
    if !samples.reduced && grid isa TriangularGrid
        return get_grid_triangles(grid)
    elseif !samples.reduced && grid isa ParallelogramGrid
        dims = ntuple(j -> maximum(ik[j] for ik in grid.grid_index_points), 2)
        rows = Dict(ik => i for (i, ik) in enumerate(grid.grid_index_points))
        triangles = NTuple{3, Int}[]
        for j in 1:dims[2]-1, i in 1:dims[1]-1
            a, b, c, d = (rows[(i, j)], rows[(i + 1, j)], rows[(i, j + 1)], rows[(i + 1, j + 1)])
            append!(triangles, [(a, b, d), (a, d, c)])
        end
        return triangles
    end
    length(samples.points) < 3 && return NTuple{3, Int}[]
    hull = convex_hull(samples.points)
    length(hull) < 3 && return NTuple{3, Int}[]
    itp = NaturalNeighbours.interpolate(first.(samples.points), last.(samples.points), zeros(length(samples.points)))
    return collect(NaturalNeighbours.each_solid_triangle(NaturalNeighbours.get_triangulation(itp)))
end

function _plot_fermi_surface(problem, solver_settings, μ;
    unfolded::Bool = false, band_num::Int = 1, T::Real = 0.01,
    plot_kwargs::NamedTuple = NamedTuple())
    _check_2d(problem)
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and nonnegative."))
    isnan(μ) && throw(ArgumentError("μ must not be NaN."))
    samples = _band_samples(problem, solver_settings; unfolded)
    _check_bands(samples.energies, [band_num])
    segments = ContourSegment[]
    for (i, j, k) in _plot_triangles(problem, samples)
        values = samples.E[[i, j, k], band_num]
        all(isfinite, values) || continue
        if samples.weighted && maximum(samples.W[[i, j, k], band_num]) < 1e-10
            continue
        end
        segment = triangle_contour_segment(samples.points[i], samples.points[j], samples.points[k], values..., Float64(μ))
        segment === nothing || push!(segments, segment)
    end
    plt = plot(; merge((aspect_ratio = :equal, xlabel = "kₓ", ylabel = "kᵧ",
        title = "Fermi surface: band $band_num", legend = false), plot_kwargs)...)
    for contour in connect_contour_segments(segments)
        plot!(plt, first.(contour), last.(contour); plot_kwargs...)
    end
    return plt
end

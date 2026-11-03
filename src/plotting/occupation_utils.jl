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
    energies, _ = _band_spectrum(problem, solver_settings; reduced)
    # Count each eigenstate once, never duplicate folded energies across FBZ sectors.
    return find_μ(energies, filling_frac * sum(length, energies); T)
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
    for (i, j, k) in _sample_triangles(problem, samples)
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

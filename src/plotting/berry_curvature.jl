function _plot_berry(problem, solver_settings; unfolded::Bool = false,
    band_selection::BandSelection = FixedBandSelection([1]), simple::Bool = false,
    interpolation_resolution::Int = 100, plot_kwargs::NamedTuple = NamedTuple())
    field = solver_settings === nothing ?
        compute_berry_curvature(problem; unfolded, band_selection) :
        compute_berry_curvature(problem, solver_settings; unfolded, band_selection)
    defaults = (legend = false, aspect_ratio = :equal,
        title = "Berry Curvature: Bands $(join(field.bands, ","))")
    if simple && field.matrix !== nothing
        return heatmap(field.matrix; merge(defaults, (xlabel = "ik1", ylabel = "ik2"), plot_kwargs)...)
    end
    defaults = merge(defaults, (xlabel = "kₓ", ylabel = "kᵧ"))
    isempty(field.points) && return plot(; merge(defaults, plot_kwargs)...)
    if simple || length(convex_hull(field.points)) < 3
        return scatter(first.(field.points), last.(field.points);
            merge(defaults, (marker_z = field.values, markerstrokewidth = 0), plot_kwargs)...)
    end
    xs, ys = _surface_coordinates(field.points, interpolation_resolution)
    itp = _sample_interpolator(field.points, field.values)
    values = [itp(SVector(x, y)) for y in ys, x in xs]
    return heatmap(xs, ys, values; merge(defaults, plot_kwargs)...)
end

plot_berry_curvature(problem::HFProblem; kwargs...) = _plot_berry(problem, nothing; kwargs...)
plot_berry_curvature(problem::HFProblem, settings::SolverSettings; kwargs...) =
    _plot_berry(problem, settings; kwargs...)
plot_simple_berry_curvature(problem::HFProblem; kwargs...) =
    _plot_berry(problem, nothing; simple = true, kwargs...)
plot_simple_berry_curvature(problem::HFProblem, settings::SolverSettings; kwargs...) =
    _plot_berry(problem, settings; simple = true, kwargs...)

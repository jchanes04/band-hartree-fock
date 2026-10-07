# Berry plots use the current block wavefunctions rather than the obsolete
# momentum-indexed ITensor interface in the original plotting implementation.
function _berry_frames(problem, solver_settings, samples, bands)
    orbitals = Tuple(values(problem.settings.iorbs))
    orbital_size = prod(dim, orbitals)
    component = samples.weighted
    local_fold = samples.reduced || component
    folds = local_fold ? get_folding_indices(problem) : nothing
    energies, states = samples.energies, samples.states
    _check_bands(energies, bands)
    isempty(bands) && throw(ArgumentError("Select at least one band for Berry curvature."))
    gridpoints = collect(get_momentum_gridpoints(problem.settings.momentum_grid))
    folding_map = component ? first(get_folding_maps(problem)) : nothing
    offsets = samples.reduced ? first(get_fold_offset_maps(problem)) : nothing
    # Fold indices are block-local, so align the orbital basis using Q offsets
    # before taking overlaps between RBZ blocks (including ragged blocks).
    global_offsets = samples.reduced ? unique(reduce(vcat, offsets)) : nothing
    offset_rows = samples.reduced ? Dict(m => i for (i, m) in enumerate(global_offsets)) : nothing
    num_rows = orbital_size * (samples.reduced ? length(global_offsets) : 1)
    frames = Vector{Matrix{ComplexF64}}(undef, length(samples.points))
    for i in eachindex(samples.points)
        block, fold_value = component ? folding_map[gridpoints[i][1]] : (i, 0)
        spatial = folds === nothing ? orbitals : (folds[block], orbitals...)
        iband = uniqueind(states[block], spatial)
        frame = zeros(ComplexF64, num_rows, length(bands))
        for (column, band) in enumerate(bands)
            band <= length(energies[block]) || continue
            state = states[block] * onehot(iband => band)
            if samples.reduced
                for f in eachval(folds[block])
                    first_row = (offset_rows[offsets[block][f]] - 1) * orbital_size + 1
                    frame[first_row:first_row + orbital_size - 1, column] =
                        vec(Array(state * onehot(folds[block] => f), orbitals...))
                end
            else
                component && (state *= onehot(folds[block] => fold_value))
                frame[:, column] = vec(Array(state, orbitals...))
            end
            weight = norm(frame[:, column])
            weight > 1e-12 && (frame[:, column] ./= weight)
        end
        frames[i] = frame
    end
    return frames
end

function _berry_flux(frames, vertices)
    product = 1.0 + 0.0im
    for i in eachindex(vertices)
        a, b = vertices[i], vertices[mod1(i + 1, length(vertices))]
        overlap = det(frames[a]' * frames[b])
        # Curvature is undefined when the selected subspace is absent or its
        # neighboring overlap is singular. Do not paint such regions as zero.
        isfinite(overlap) && abs(overlap) > 1e-12 || return NaN
        product *= overlap / abs(overlap)
    end
    return angle(product) / (2π)
end

function _berry_field(problem, solver_settings; unfolded = false,
    band_selection::BandSelection = FixedBandSelection([1]))
    _check_2d(problem)
    samples = _band_samples(problem, solver_settings; unfolded)
    bands = compute_multiplet_indices(problem, band_selection)
    length(unique(bands)) == length(bands) || throw(ArgumentError("Berry bands must be distinct."))
    frames = _berry_frames(problem, solver_settings, samples, bands)
    grid = problem.settings.momentum_grid
    points = SVector{2, Float64}[]
    values = Float64[]
    matrix = nothing
    if !samples.reduced && grid isa ParallelogramGrid
        dims = ntuple(j -> maximum(ik[j] for ik in grid.grid_index_points), 2)
        rowmap = Dict(ik => i for (i, ik) in enumerate(grid.grid_index_points))
        wrap = grid.wrap_edges
        nx, ny = dims .- (wrap ? 0 : 1)
        matrix = fill(NaN, ny, nx)
        for j in 1:ny, i in 1:nx
            next_i, next_j = mod1(i + 1, dims[1]), mod1(j + 1, dims[2])
            vertices = (rowmap[(i, j)], rowmap[(next_i, j)],
                rowmap[(next_i, next_j)], rowmap[(i, next_j)])
            value = _berry_flux(frames, vertices)
            matrix[j, i] = value
            # Anchor wrapped plaquettes at their first gridpoint; averaging
            # their wrapped vertices would put them in the middle of the BZ.
            push!(points, samples.points[first(vertices)])
            push!(values, value)
        end
    else
        for triangle in _plot_triangles(problem, samples)
            vertices = collect(triangle)
            a, b, c = samples.points[vertices]
            det(hcat(b - a, c - a)) < 0 && reverse!(vertices)
            push!(points, (a + b + c) / 3)
            push!(values, _berry_flux(frames, vertices))
        end
    end
    return (; points, values, matrix, bands)
end

function _plot_berry(problem, solver_settings; unfolded::Bool = false,
    band_selection::BandSelection = FixedBandSelection([1]), simple::Bool = false,
    interpolation_resolution::Int = 100, plot_kwargs::NamedTuple = NamedTuple())
    field = _berry_field(problem, solver_settings; unfolded, band_selection)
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

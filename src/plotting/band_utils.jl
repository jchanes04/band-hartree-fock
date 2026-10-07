using Plots, ITensors, LinearAlgebra, StaticArrays, NaturalNeighbours
using LazySets: convex_hull, VPolygon
using .Utils
using .HartreeFock: SolverSettings, get_interacting_bands
using .Analysis: BandSelection, FixedBandSelection, compute_multiplet_indices
using ..BandHartreeFock: ParallelogramGrid, NoInteraction

# The bare Hamiltonian always lives on the original grid. Only RBZ displays
# diagonalize its folded blocks; bare unfolded displays retain orbital bands.
function _plot_spectrum(problem, solver_settings = nothing; reduced = false)
    folded = problem.momentum_structure isa FoldedMomentum
    if folded && (solver_settings === nothing || problem.interaction isa NoInteraction)
        if reduced || solver_settings !== nothing
            energies, states, _ = diagonalize_folded_hamiltonian(
                problem, fold_full_tensor(problem, problem.hamiltonian))
            return energies, states
        end
    end
    return solver_settings === nothing ? get_noninteracting_bands(problem) :
        get_interacting_bands(problem, solver_settings)
end

function _check_bands(energies, band_nums)
    max_band = maximum(length, energies)
    bands = band_nums === nothing ? collect(1:max_band) : collect(band_nums)
    all(b -> 1 <= b <= max_band, bands) ||
        throw(ArgumentError("Requested bands must lie between 1 and $max_band."))
    return bands
end

function _check_color_operator(problem, operator)
    operator === nothing && return
    orbitals = Tuple(values(problem.settings.iorbs))
    expected = (orbitals..., prime.(orbitals)...)
    issetequal(inds(operator), expected) ||
        throw(ArgumentError("Band color operator must contain exactly the orbital indices and their primes."))
end

function _orbital_expectation(state, operator, orbitals)
    # Operator rows are unprimed and columns primed. Prime the ket, not the
    # bra, so complex operators are not inadvertently transposed.
    ket = replaceinds(state, orbitals, prime.(orbitals))
    return real(scalar(dag(state) * operator * ket))
end

# One sample per plotted momentum, padded with NaN for absent ragged bands.
# A folded unfolded sample uses its local fold component's spectral weight.
function _band_samples(problem, solver_settings = nothing;
    unfolded::Bool = false, band_color_operator = nothing)
    _check_color_operator(problem, band_color_operator)
    folded = problem.momentum_structure isa FoldedMomentum
    reduced = folded && !unfolded
    component = folded && unfolded && solver_settings !== nothing
    energies, states = _plot_spectrum(problem, solver_settings; reduced)
    gridpoints = collect(get_momentum_gridpoints(problem.settings.momentum_grid))
    points = reduced ? get_RBZ_points(problem) : last.(gridpoints)
    nb = maximum(length, energies)
    E = fill(NaN, length(points), nb)
    W = zeros(length(points), nb)
    C = band_color_operator === nothing ? nothing : fill(NaN, length(points), nb)
    orbitals = Tuple(values(problem.settings.iorbs))
    folds = folded && (reduced || component) ? get_folding_indices(problem) : nothing
    folding_map = component ? first(get_folding_maps(problem)) : nothing
    for i in eachindex(points)
        block, fold_value = component ? folding_map[gridpoints[i][1]] : (i, 0)
        if !component && C === nothing
            E[i, 1:length(energies[block])] = energies[block]
            W[i, 1:length(energies[block])] .= 1.0
            continue
        end
        spatial = folds === nothing ? orbitals : (folds[block], orbitals...)
        iband = uniqueind(states[block], spatial)
        for band in eachindex(energies[block])
            E[i, band] = energies[block][band]
            state = states[block] * onehot(iband => band)
            if component
                state *= onehot(folds[block] => fold_value)
            end
            weight = component ? clamp(norm(state)^2, 0.0, 1.0) : 1.0
            W[i, band] = weight
            if C !== nothing
                # In the RBZ the operator is identity on the local fold space.
                value = _orbital_expectation(state, band_color_operator, orbitals)
                C[i, band] = component ? (weight > 1e-14 ? value / weight : 0.0) : value
            end
        end
    end
    return (; points, E, W, C, energies, states, weighted = component, reduced)
end

function _check_2d(problem::HFProblem{D}) where D
    D == 2 || throw(ArgumentError("This plot is only implemented for 2D systems."))
end

# Natural-neighbor interpolation needs noncollinear support. For tiny RBZs
# (including one-dimensional support), use exact or linear interpolation.
function _sample_interpolator(points, values; extrapolate::Bool = false)
    valid = findall(isfinite, values)
    isempty(valid) && return k -> NaN
    pts, vals = points[valid], values[valid]
    origin = first(pts)
    farthest = argmax([norm(p - origin) for p in pts])
    displacement = pts[farthest] - origin
    if norm(displacement) < 1e-12
        return k -> norm(k - origin) < 1e-10 ? vals[1] : NaN
    end
    direction = normalize(displacement)
    collinear = all(p -> abs(det(hcat(direction, p - origin))) < 1e-10, pts)
    if collinear
        order = sortperm([dot(p - origin, direction) for p in pts])
        positions = [dot(pts[i] - origin, direction) for i in order]
        ordered_values = vals[order]
        on_line = findall(p -> abs(det(hcat(direction, p - origin))) < 1e-10, points)
        support_order = sort(on_line; by = i -> dot(points[i] - origin, direction))
        support_positions = [dot(points[i] - origin, direction) for i in support_order]
        return function(k)
            abs(det(hcat(direction, k - origin))) < 1e-10 || return NaN
            s = dot(k - origin, direction)
            positions[1] - 1e-10 <= s <= positions[end] + 1e-10 || return NaN
            s = clamp(s, positions[1], positions[end])
            h = clamp(searchsortedlast(support_positions, s), 1, length(support_positions))
            if isapprox(s, support_positions[h]; atol = 1e-10)
                isfinite(values[support_order[h]]) || return NaN
            elseif h == length(support_positions) ||
                !(isfinite(values[support_order[h]]) && isfinite(values[support_order[h + 1]]))
                return NaN
            end
            j = clamp(searchsortedlast(positions, s), 1, length(positions) - 1)
            t = (s - positions[j]) / (positions[j + 1] - positions[j])
            return (1 - t) * ordered_values[j] + t * ordered_values[j + 1]
        end
    end
    vertices = convex_hull(pts)
    hull = VPolygon(vertices)
    itp = NaturalNeighbours.interpolate(first.(pts), last.(pts), vals)
    # A separate mask prevents interpolation across missing local bands.
    support = length(valid) == length(points) ? nothing :
        NaturalNeighbours.interpolate(first.(points), last.(points), Float64.(isfinite.(values)))
    return function(k)
        if !(k ∈ hull)
            extrapolate && support === nothing || return NaN
            # Extend a complete FBZ band by its nearest boundary value. Never
            # extrapolate missing-band masks or folded RBZ support.
            projections = map(eachindex(vertices)) do i
                a, b = vertices[i], vertices[mod1(i + 1, length(vertices))]
                t = clamp(dot(k - a, b - a) / sum(abs2, b - a), 0.0, 1.0)
                a + t * (b - a)
            end
            k = projections[argmin([norm(p - k) for p in projections])]
        end
        if support !== nothing
            mask = support(k[1], k[2]; method = NaturalNeighbours.Triangle())
            isfinite(mask) && isapprox(mask, 1.0; atol = 1e-10) || return NaN
        end
        return itp(k[1], k[2])
    end
end

function _draw_band_slice(samples, x, query_points;
    band_nums = nothing, plot_kwargs::NamedTuple = NamedTuple(), rows = nothing,
    title = "Bands along slice")
    bands = _check_bands(samples.energies, band_nums)
    plt = plot(; merge((xlabel = "k∥", ylabel = "Energy", title), plot_kwargs)...)
    for band in bands
        E = rows === nothing ? _sample_interpolator(samples.points, samples.E[:, band]).(query_points) : samples.E[rows, band]
        C = samples.C === nothing ? nothing : (rows === nothing ?
            _sample_interpolator(samples.points, samples.C[:, band]).(query_points) : samples.C[rows, band])
        defaults = (label = "Band $band",)
        if samples.weighted
            W = rows === nothing ? _sample_interpolator(samples.points, samples.W[:, band]).(query_points) : samples.W[rows, band]
            valid = findall(i -> isfinite(E[i]) && isfinite(W[i]), eachindex(E))
            isempty(valid) && continue
            color = C === nothing ? NamedTuple() : (marker_z = C[valid],)
            scatter!(plt, x[valid], E[valid]; merge(defaults,
                (markerstrokewidth = 0, markeralpha = clamp.(W[valid], 0.0, 1.0)), color, plot_kwargs)...)
        else
            color = C === nothing ? NamedTuple() : (line_z = C,)
            plot!(plt, x, E; merge(defaults, color, plot_kwargs)...)
        end
    end
    return plt
end

function _plot_direction(problem, solver_settings, direction;
    unfolded::Bool = false, offset::Real = 0.0, band_nums = nothing,
    band_color_operator = nothing, interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple())
    _check_2d(problem)
    samples = _band_samples(problem, solver_settings; unfolded, band_color_operator)
    direction_hat, _, s, points = _direction_slice_geometry(
        samples.points, direction, offset, interpolation_resolution)
    return _draw_band_slice(samples, collect(s), points; band_nums, plot_kwargs,
        title = "Bands along direction $(Tuple(direction_hat)), offset = $offset")
end

function _plot_kaxis(problem::HFProblem{D}, solver_settings, kaxis::Int; kwargs...) where D
    1 <= kaxis <= D || throw(ArgumentError("kaxis must lie between 1 and $D."))
    return _plot_direction(problem, solver_settings,
        SVector{D, Float64}(ntuple(i -> i == kaxis ? 1.0 : 0.0, D)); kwargs...)
end

function _grid_slice_geometry(grid::ParallelogramGrid, grid_index::Int, fixed_index_vals)
    dims = ntuple(j -> maximum(ik[j] for ik in grid.grid_index_points), length(grid.grid_basis))
    1 <= grid_index <= length(dims) || throw(ArgumentError("Invalid grid_index."))
    fixed = fixed_index_vals === nothing ? cld.(dims, 2) : fixed_index_vals
    length(fixed) == length(dims) || throw(ArgumentError("fixed_index_vals must have one value per grid index."))
    all(i -> 1 <= fixed[i] <= dims[i], eachindex(dims)) ||
        throw(ArgumentError("fixed_index_vals contains an out-of-range index."))
    rows = [i for (i, ik) in enumerate(grid.grid_index_points)
        if all(j -> j == grid_index || ik[j] == fixed[j], eachindex(dims))]
    direction = normalize(get_grid_basis(grid)[grid_index])
    points = grid.grid_k_points[rows]
    return rows, points, direction
end

function _grid_slice_geometry(grid::TriangularGrid, axis::TriangularAxis, fixed_index_vals)
    fixed_index_vals === nothing || throw(ArgumentError("Triangular slices do not take fixed_index_vals."))
    slice = get_grid_slice(grid, axis)
    isempty(slice) && throw(ArgumentError("Grid slice contains no momentum points."))
    angle = get_axis_angle(grid, axis)
    return first.(slice), last.(slice), SVector(cos(angle), sin(angle))
end

_grid_slice_geometry(grid::TriangularGrid, axis::Int, fixed) =
    _grid_slice_geometry(grid, TriangularAxis(VertexAxis, axis), fixed)

function _plot_grid_slice(problem, solver_settings, axis;
    unfolded::Bool = false, fixed_index_vals = nothing, band_nums = nothing,
    band_color_operator = nothing, interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple())
    grid = problem.settings.momentum_grid
    rows, points, direction = _grid_slice_geometry(grid, axis, fixed_index_vals)
    samples = _band_samples(problem, solver_settings; unfolded, band_color_operator)
    if samples.reduced
        _check_2d(problem)
        offset_hat = SVector(direction[2], -direction[1])
        offset = dot(first(points), offset_hat)
        _, _, x, queries = _direction_slice_geometry(samples.points, direction, offset, interpolation_resolution)
        return _draw_band_slice(samples, collect(x), queries; band_nums, plot_kwargs,
            title = "RBZ bands along $axis")
    end
    return _draw_band_slice(samples, [dot(k, direction) for k in points], points;
        band_nums, plot_kwargs, rows, title = "Bands along $axis")
end

function _plot_aligned_slice(problem, solver_settings, ik_slice;
    horiz_axis_vals = collect(1:length(ik_slice)), band_nums = nothing,
    band_color_operator = nothing, plot_kwargs::NamedTuple = NamedTuple())
    samples = _band_samples(problem, solver_settings; unfolded = true, band_color_operator)
    rowmap = Dict(ik => i for (i, (ik, _)) in enumerate(get_momentum_gridpoints(problem.settings.momentum_grid)))
    rows = [rowmap[ik] for ik in ik_slice]
    length(horiz_axis_vals) == length(rows) || throw(DimensionMismatch("Slice coordinates and indices must have equal lengths."))
    return _draw_band_slice(samples, collect(horiz_axis_vals), samples.points[rows];
        band_nums, plot_kwargs, rows)
end

function _surface_coordinates(points, resolution)
    resolution >= 2 || throw(ArgumentError("interpolation_resolution must be at least 2."))
    xmin, xmax = extrema(first.(points))
    ymin, ymax = extrema(last.(points))
    return collect(LinRange(xmin, xmax, resolution)), collect(LinRange(ymin, ymax, resolution))
end

function _plot_surface(problem, solver_settings;
    unfolded::Bool = false, band_num::Int = 1, interpolation_resolution::Int = 100,
    min_weight::Real = 1e-6, extrapolate::Bool = true,
    plot_kwargs::NamedTuple = NamedTuple())
    _check_2d(problem)
    interpolation_resolution >= 2 || throw(ArgumentError("interpolation_resolution must be at least 2."))
    0 <= min_weight <= 1 || throw(ArgumentError("min_weight must lie in [0, 1]."))
    samples = _band_samples(problem, solver_settings; unfolded)
    _check_bands(samples.energies, [band_num])
    grid = problem.settings.momentum_grid
    defaults = (legend = false, xlabel = "kₓ", ylabel = "kᵧ", zlabel = "Energy",
        title = "$(samples.reduced ? "RBZ " : "")Band $band_num")
    if length(convex_hull(samples.points)) < 3
        valid = findall(i -> isfinite(samples.E[i, band_num]) &&
            (!samples.weighted || samples.W[i, band_num] >= min_weight), eachindex(samples.points))
        return scatter3d(first.(samples.points[valid]), last.(samples.points[valid]),
            samples.E[valid, band_num]; merge(defaults, plot_kwargs)...)
    end
    # Preserve exact rectangular samples, including nonsquare grids. Physical
    # Cartesian coordinates determine whether this shortcut is applicable.
    xs = sort(unique(first.(samples.points)))
    ys = sort(unique(last.(samples.points)))
    rectangular = !samples.reduced && grid isa ParallelogramGrid &&
        length(xs) * length(ys) == length(samples.points)
    if rectangular
        Z = fill(NaN, length(ys), length(xs))
        for (i, k) in enumerate(samples.points)
            if !samples.weighted || samples.W[i, band_num] >= min_weight
                Z[searchsortedfirst(ys, k[2]), searchsortedfirst(xs, k[1])] = samples.E[i, band_num]
            end
        end
    else
        xs, ys = _surface_coordinates(samples.points, interpolation_resolution)
        extend = extrapolate && !samples.reduced && !samples.weighted && grid isa ParallelogramGrid
        energy = _sample_interpolator(samples.points, samples.E[:, band_num]; extrapolate = extend)
        weight = _sample_interpolator(samples.points, samples.W[:, band_num])
        Z = [samples.weighted && !(weight(SVector(x, y)) >= min_weight) ? NaN :
            energy(SVector(x, y)) for y in ys, x in xs]
    end
    return surface(xs, ys, Z; merge(defaults, plot_kwargs)...)
end


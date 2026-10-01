using Parameters, LinearAlgebra, ITensors, Roots, NaturalNeighbours
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem
using LazySets: convex_hull, VPolygon

function plot_bands_along_direction(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, direction;
    unfolded::Bool = false,
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if unfolded
        return plot_bands_along_direction_unfolded(
            problem, solver_settings, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_direction_reduced(
            problem, solver_settings, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_bands_along_direction_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, direction;
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "`plot_bands_along_direction_reduced` is only implemented " *
            "for 2D systems."
        ))
    end

    interacting_bands = get_interacting_bands(problem, solver_settings)
    energies = interacting_bands[1]

    reduced_k_points = get_RBZ_points(problem)

    if length(reduced_k_points) != length(energies)
        throw(ErrorException(
            "RBZ point count does not match the number of folded blocks."
        ))
    end

    (
        direction_hat,
        hull_polygon,
        s_grid,
        slice_k_points
    ) = _direction_slice_geometry(
        reduced_k_points,
        direction,
        offset,
        interpolation_resolution
    )

    all_kxs = [k[1] for k in reduced_k_points]
    all_kys = [k[2] for k in reduced_k_points]

    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(b -> !(1 <= b <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    plt = plot()

    for band_num in band_nums
        has_band = [
            band_num <= length(energies[block])
            for block in eachindex(energies)
        ]

        valid_blocks = findall(has_band)

        if length(valid_blocks) < 3
            @warn(
                "Skipping band $band_num: it exists at only " *
                "$(length(valid_blocks)) RBZ points."
            )
            continue
        end

        valid_kxs = [
            reduced_k_points[block][1]
            for block in valid_blocks
        ]
        valid_kys = [
            reduced_k_points[block][2]
            for block in valid_blocks
        ]
        valid_Es = [
            real(energies[block][band_num])
            for block in valid_blocks
        ]

        energy_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_Es
        )

        # Mask regions in which this local band does not exist.
        support_itp = NaturalNeighbours.interpolate(
            all_kxs,
            all_kys,
            Float64.(has_band)
        )

        E_slice = fill(NaN, length(s_grid))

        for i in eachindex(slice_k_points)
            k = slice_k_points[i]

            if !(k ∈ hull_polygon)
                continue
            end

            support = support_itp(
                k[1], k[2];
                method = NaturalNeighbours.Triangle()
            )

            if isfinite(support) &&
               isapprox(support, 1.0; atol=1e-10)

                E_slice[i] = energy_itp(k[1], k[2])
            end
        end

        series_kwargs = merge(
            (label = "Band $band_num",),
            plot_kwargs
        )

        plot!(
            plt,
            s_grid,
            E_slice;
            series_kwargs...
        )
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(
            plt,
            "Reduced bands along direction " *
            @sprintf(
                "(%.3G, %.3G), offset = %.3G",
                direction_hat[1],
                direction_hat[2],
                offset
            )
        )
    end

    return plt
end

function plot_bands_along_direction_unfolded(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, direction;
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "`plot_bands_along_direction_unfolded` is only implemented " *
            "for 2D systems."
        ))
    end

    @unpack momentum_grid, iorbs = problem.settings

    interacting_bands = get_interacting_bands(problem, solver_settings)

    energies = interacting_bands[1]
    wavefunctions = interacting_bands[2]

    folding_map, _ = get_folding_maps(problem)
    folding_indices = get_folding_indices(problem)

    momentum_gridpoints = get_momentum_gridpoints(momentum_grid)

    k_points = [k for (_, k) in momentum_gridpoints]

    (
        direction_hat,
        hull_polygon,
        s_grid,
        slice_k_points
    ) = _direction_slice_geometry(
        k_points,
        direction,
        offset,
        interpolation_resolution
    )

    all_kxs = [k[1] for k in k_points]
    all_kys = [k[2] for k in k_points]

    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(b -> !(1 <= b <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    orb_inds = Tuple(values(iorbs))

    plt = plot()

    for band_num in band_nums
        has_band = Bool[]
        E_vals = Float64[]
        weight_vals = Float64[]

        for (ik_vals, _) in momentum_gridpoints

            #
            # Map this FBZ momentum to its RBZ block and local fold
            # component.
            #
            block, ifold_val = folding_map[ik_vals]

            if band_num > length(energies[block])
                push!(has_band, false)
                push!(E_vals, 0.0)
                push!(weight_vals, 0.0)
                continue
            end

            push!(has_band, true)
            push!(
                E_vals,
                real(energies[block][band_num])
            )

            ifold = folding_indices[block]

            #
            # Infer the local band index directly from this block's
            # wavefunction tensor, avoiding any global band-index API.
            #
            iband = uniqueind(
                wavefunctions[block],
                (ifold, orb_inds...)
            )

            #
            # Select this RBZ eigenstate and this FBZ fold component.
            # The remaining indices are orbital indices.
            #
            ψ_component = wavefunctions[block] * onehot(iband => band_num) * onehot(ifold => ifold_val)

            weight = real(norm(ψ_component)^2)

            push!(
                weight_vals,
                clamp(weight, 0.0, 1.0)
            )
        end

        valid_points = findall(has_band)

        if length(valid_points) < 3
            @warn(
                "Skipping band $band_num: it has insufficient FBZ support."
            )
            continue
        end

        valid_kxs = all_kxs[valid_points]
        valid_kys = all_kys[valid_points]
        valid_Es = E_vals[valid_points]
        valid_weights = weight_vals[valid_points]

        energy_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_Es
        )

        weight_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_weights
        )

        support_itp = NaturalNeighbours.interpolate(
            all_kxs,
            all_kys,
            Float64.(has_band)
        )

        E_slice = fill(NaN, length(s_grid))
        weight_slice = fill(NaN, length(s_grid))

        for i in eachindex(slice_k_points)
            k = slice_k_points[i]

            if !(k ∈ hull_polygon)
                continue
            end

            support = support_itp(
                k[1], k[2];
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol=1e-10)
            )
                continue
            end

            E_slice[i] = energy_itp(k[1], k[2])

            weight_slice[i] = clamp(
                weight_itp(k[1], k[2]),
                0.0,
                1.0
            )
        end

        #
        # Don't send NaN alpha values to Plots; explicitly select the
        # valid points.
        #
        valid_slice_points = findall(
            i ->
                isfinite(E_slice[i]) &&
                isfinite(weight_slice[i]),
            eachindex(E_slice)
        )

        isempty(valid_slice_points) && continue

        s_vals = collect(s_grid)[valid_slice_points]

        series_kwargs = merge(
            (
                label = "Band $band_num",
                markerstrokewidth = 0,
            ),
            plot_kwargs
        )

        scatter!(
            plt,
            s_vals,
            E_slice[valid_slice_points];
            markeralpha = weight_slice[valid_slice_points],
            series_kwargs...
        )
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(
            plt,
            "Unfolded bands along direction " *
            @sprintf(
                "(%.3G, %.3G), offset = %.3G",
                direction_hat[1],
                direction_hat[2],
                offset
            )
        )
    end

    return plt
end

function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG, P, HT, MS},
    solver_settings::SolverSettings,
    axis::TriangularAxis;
    unfolded::Bool = false,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid,
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    if unfolded
        return plot_bands_along_grid_slice_unfolded(
            problem,
            solver_settings,
            axis;
            band_nums = band_nums,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_grid_slice_reduced(
            problem,
            solver_settings,
            axis;
            band_nums = band_nums,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_bands_along_grid_slice_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS},
    solver_settings::SolverSettings,
    axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid,
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, = problem.settings

    interacting_bands = get_interacting_bands(
        problem,
        solver_settings
    )

    energies = interacting_bands[1]

    reduced_k_points = get_RBZ_points(problem)
    folding_map, _ = get_folding_maps(problem)

    if length(reduced_k_points) != length(energies)
        throw(ErrorException(
            "RBZ point count does not match the number of folded blocks."
        ))
    end

    #
    # Exact FBZ grid slice. get_grid_slice is assumed to return
    #
    #     (iblock, ik_vals, k)
    #
    # ordered from negative to positive momentum along the axis.
    #
    grid_slice = get_grid_slice(momentum_grid, axis)

    if length(grid_slice) < 2
        throw(ErrorException(
            "Grid slice contains fewer than two momentum points."
        ))
    end

    k_first = first(grid_slice)[3]
    k_last = last(grid_slice)[3]

    slice_direction = normalize(k_last - k_first)

    #
    # Keep only points whose actual FBZ momentum is also the chosen RBZ
    # representative of its folded block.
    #
    # This gives the exact portion of the requested grid axis lying in
    # the RBZ, without any interpolation.
    #
    reduced_slice = Tuple{Int, typeof(k_first)}[]

    for (_, ik_vals, k) in grid_slice
        block, _ = folding_map[ik_vals]

        if isapprox(
            k,
            reduced_k_points[block];
            atol = 1e-10,
            rtol = 1e-10
        )
            push!(reduced_slice, (block, k))
        end
    end

    isempty(reduced_slice) &&
        throw(ErrorException(
            "No RBZ grid points lie along the requested triangular axis."
        ))

    horiz_axis_vals = [
        dot(k, slice_direction)
        for (_, k) in reduced_slice
    ]

    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(b -> !(1 <= b <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    plt = plot()

    for band_num in band_nums
        #
        # Folded blocks are ragged, so a particular band need not exist
        # at every point of the slice. NaN naturally breaks the plotted
        # line across such regions.
        #
        E_slice = [
            band_num <= length(energies[block]) ?
                real(energies[block][band_num]) :
                NaN
            for (block, _) in reduced_slice
        ]

        if all(isnan, E_slice)
            continue
        end

        series_kwargs = merge(
            (label = "Band $band_num",),
            plot_kwargs
        )

        plot!(
            plt,
            horiz_axis_vals,
            E_slice;
            series_kwargs...
        )
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(plt, "Reduced bands along $axis")
    end

    return plt
end

function plot_bands_along_kaxis(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, kaxis::Int;
    unfolded = false,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if !(1 <= kaxis <= D)
        throw(ArgumentError(
            "kaxis = $kaxis must lie between 1 and $D."
        ))
    end

    direction = SVector{D, Float64}(
        ntuple(i -> i == kaxis ? 1.0 : 0.0, D)
    )

    if unfolded
        return plot_bands_along_direction_unfolded(
            problem, solver_settings, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_direction_reduced(
            problem, solver_settings, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    unfolded::Bool = false,
    band_num::Int = 1,
    interpolation_resolution::Int = 100,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if unfolded
        return plot_3d_band_structure_unfolded(
            problem, solver_settings;
            band_num = band_num,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_3d_band_structure_reduced(
            problem, solver_settings;
            band_num = band_num,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_3d_band_structure_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    band_num::Int64 = 1,
    interpolation_resolution::Int = 100,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "`plot_3d_band_structure_reduced` is only implemented " *
            "for 2D systems."
        ))
    end

    #
    # For FoldedMomentum:
    #
    #     energies[block][band]
    #
    # with bands sorted by energy independently within each RBZ block.
    #
    energies, _ = get_interacting_bands(
        problem,
        solver_settings
    )

    reduced_k_points = get_RBZ_points(problem)

    if length(reduced_k_points) != length(energies)
        throw(ErrorException(
            "Number of RBZ points does not match the number of " *
            "interacting folded blocks."
        ))
    end

    max_num_bands = maximum(length, energies)

    if !(1 <= band_num <= max_num_bands)
        throw(ArgumentError(
            "band_num = $band_num is outside the available range " *
            "1:$max_num_bands."
        ))
    end

    #
    # A band can be absent from some local folded blocks.
    #
    has_band = [
        band_num <= length(energies[block])
        for block in eachindex(energies)
    ]

    valid_blocks = findall(has_band)

    if length(valid_blocks) < 3
        throw(ArgumentError(
            "Band $band_num exists at only $(length(valid_blocks)) RBZ " *
            "points, so a 2D surface cannot be interpolated."
        ))
    end

    all_kxs = [k[1] for k in reduced_k_points]
    all_kys = [k[2] for k in reduced_k_points]

    valid_kxs = [
        reduced_k_points[block][1]
        for block in valid_blocks
    ]
    valid_kys = [
        reduced_k_points[block][2]
        for block in valid_blocks
    ]
    valid_Es = [
        real(energies[block][band_num])
        for block in valid_blocks
    ]

    #
    # Interpolate the energy only from points at which this band exists.
    #
    energy_itp = NaturalNeighbours.interpolate(
        valid_kxs,
        valid_kys,
        valid_Es
    )

    #
    # Separately interpolate a 0/1 support function over the entire RBZ.
    #
    # Triangle interpolation has value 1 throughout a triangle exactly
    # when all three vertices contain this band.
    #
    support_itp = NaturalNeighbours.interpolate(
        all_kxs,
        all_kys,
        Float64.(has_band)
    )

    #
    # The RBZ is convex, but the interpolation grid is rectangular.
    # Explicitly mask everything outside its convex hull.
    #
    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    min_kx, max_kx = extrema(all_kxs)
    min_ky, max_ky = extrema(all_kys)

    kx_grid = LinRange(
        min_kx,
        max_kx,
        interpolation_resolution
    )
    ky_grid = LinRange(
        min_ky,
        max_ky,
        interpolation_resolution
    )

    #
    # Plots.surface(x, y, E) interprets
    #
    #     E[ky_idx, kx_idx]
    #
    # so the first dimension is ky and the second is kx.
    #
    E_grid = fill(
        NaN,
        length(ky_grid),
        length(kx_grid)
    )

    for (ky_idx, ky) in enumerate(ky_grid)
        for (kx_idx, kx) in enumerate(kx_grid)
            k = SVector(kx, ky)

            #
            # No extrapolation outside the RBZ.
            #
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Do not bridge across regions where this particular local
            # folded band is undefined.
            #
            support = support_itp(
                kx,
                ky;
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol = 1e-10)
            )
                continue
            end

            E_grid[ky_idx, kx_idx] = energy_itp(kx, ky)
        end
    end

    plt = plot(; legend = false)

    surface!(
        plt,
        kx_grid,
        ky_grid,
        E_grid;
        plot_kwargs...
    )

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "kx")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "ky")
    end

    if !haskey(plot_kwargs, :zlabel)
        zlabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(plt, "Reduced-BZ band $band_num")
    end

    return plt
end


function plot_3d_band_structure_unfolded(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    band_num::Int64 = 1,
    interpolation_resolution::Int = 100,
    min_weight::Real = 1e-6,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "`plot_3d_band_structure_unfolded` is only implemented " *
            "for 2D systems."
        ))
    end

    @unpack momentum_grid, iorbs = problem.settings

    #
    # For FoldedMomentum:
    #
    #     energies[block][band]
    #
    # and wavefunctions[block] carries the local folding index,
    # orbital indices, and a local band index.
    #
    energies, wavefunctions = get_interacting_bands(
        problem,
        solver_settings
    )

    folding_indices = get_folding_indices(problem)
    folding_map, _ = get_folding_maps(problem)

    max_num_bands = maximum(length, energies)

    if !(1 <= band_num <= max_num_bands)
        throw(ArgumentError(
            "band_num = $band_num is outside the available range " *
            "1:$max_num_bands."
        ))
    end

    momentum_gridpoints = get_momentum_gridpoints(momentum_grid)

    k_points = [k for (_, k) in momentum_gridpoints]
    all_kxs = [k[1] for k in k_points]
    all_kys = [k[2] for k in k_points]

    orb_inds = Tuple(values(iorbs))

    #
    # Construct the unfolded energy and spectral weight at every
    # original-FBZ momentum.
    #
    # Each FBZ point maps to
    #
    #     (RBZ block, local fold value).
    #
    has_band = Bool[]
    E_vals = Float64[]
    weight_vals = Float64[]

    for (ik_vals, _) in momentum_gridpoints
        block, ifold_val = folding_map[ik_vals]

        #
        # Ragged folding means this RBZ block might not contain the
        # requested band.
        #
        if band_num > length(energies[block])
            push!(has_band, false)
            push!(E_vals, 0.0)
            push!(weight_vals, 0.0)
            continue
        end

        push!(has_band, true)
        push!(
            E_vals,
            real(energies[block][band_num])
        )

        ifold = folding_indices[block]

        #
        # The remaining unique index on the eigenvector tensor is the
        # local band index.
        #
        iband = uniqueind(
            wavefunctions[block],
            (ifold, orb_inds...)
        )

        #
        # Select both:
        #
        #   - the requested folded eigenstate
        #   - the fold component corresponding to this FBZ momentum
        #
        # leaving only orbital indices.
        #
        ψ_component =
            wavefunctions[block] *
            onehot(iband => band_num) *
            onehot(ifold => ifold_val)

        #
        # Unfolded spectral weight:
        #
        #     W_n(k) = Σ_α |ψ_{n,block}(ifold(k), α)|²
        #
        weight = real(norm(ψ_component)^2)

        push!(
            weight_vals,
            clamp(weight, 0.0, 1.0)
        )
    end

    valid_points = findall(has_band)

    if length(valid_points) < 3
        throw(ArgumentError(
            "Band $band_num has only $(length(valid_points)) valid " *
            "FBZ points, so a 2D surface cannot be interpolated."
        ))
    end

    valid_kxs = all_kxs[valid_points]
    valid_kys = all_kys[valid_points]

    valid_Es = E_vals[valid_points]
    valid_weights = weight_vals[valid_points]

    #
    # Smooth interpolation of both energy and unfolded spectral weight.
    #
    energy_itp = NaturalNeighbours.interpolate(
        valid_kxs,
        valid_kys,
        valid_Es
    )

    weight_itp = NaturalNeighbours.interpolate(
        valid_kxs,
        valid_kys,
        valid_weights
    )

    #
    # Keep a separate support mask so interpolation does not bridge
    # regions in which the local RBZ band itself does not exist.
    #
    support_itp = NaturalNeighbours.interpolate(
        all_kxs,
        all_kys,
        Float64.(has_band)
    )

    #
    # Restrict the rectangular interpolation grid to the actual FBZ.
    #
    hull_vertices = convex_hull(k_points)
    hull_polygon = VPolygon(hull_vertices)

    min_kx, max_kx = extrema(all_kxs)
    min_ky, max_ky = extrema(all_kys)

    kx_grid = LinRange(
        min_kx,
        max_kx,
        interpolation_resolution
    )

    ky_grid = LinRange(
        min_ky,
        max_ky,
        interpolation_resolution
    )

    #
    # Plots.surface uses
    #
    #     Z[ky_idx, kx_idx].
    #
    E_grid = fill(
        NaN,
        length(ky_grid),
        length(kx_grid)
    )

    weight_grid = fill(
        NaN,
        length(ky_grid),
        length(kx_grid)
    )

    for (ky_idx, ky) in enumerate(ky_grid)
        for (kx_idx, kx) in enumerate(kx_grid)
            k = SVector(kx, ky)

            #
            # Never extrapolate outside the original FBZ.
            #
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Require this folded band to exist throughout the local
            # interpolation triangle.
            #
            support = support_itp(
                kx,
                ky;
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol = 1e-10)
            )
                continue
            end

            weight = clamp(
                weight_itp(kx, ky),
                0.0,
                1.0
            )

            #
            # A zero-weight copy of the RBZ eigenvalue is not part of
            # the physical unfolded spectrum. Mask sufficiently small
            # weights so those artificial surfaces are not rendered.
            #
            if weight < min_weight
                continue
            end

            E_grid[ky_idx, kx_idx] = energy_itp(kx, ky)
            weight_grid[ky_idx, kx_idx] = weight
        end
    end

    plt = plot(; legend = false)

    #
    # Color the unfolded surface by spectral weight.
    #
    # `plot_kwargs` is merged last so the caller can override generic
    # display settings such as clims if desired.
    #
    surface_kwargs = merge(
        (
            fill_z = weight_grid,
            clims = (0.0, 1.0),
        ),
        plot_kwargs
    )

    surface!(
        plt,
        kx_grid,
        ky_grid,
        E_grid;
        surface_kwargs...
    )

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "kx")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "ky")
    end

    if !haskey(plot_kwargs, :zlabel)
        zlabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(
            plt,
            "Unfolded band $band_num"
        )
    end

    return plt
end
using Parameters, LinearAlgebra, ITensors, Roots, NaturalNeighbours
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem
using LazySets: convex_hull, VPolygon

function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG, P, HT, MS}, grid_index::Int;
    unfolded::Bool = false,
    fixed_index_vals::Union{NTuple{N, Int}, Nothing} = nothing,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where {
    D, N, N_fold,
    MG <: ParallelogramGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if unfolded
        return plot_bands_along_grid_slice_unfolded(
            problem, grid_index;
            fixed_index_vals = fixed_index_vals,
            band_nums = band_nums,
            band_color_operator = band_color_operator,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_grid_slice_reduced(
            problem, grid_index;
            fixed_index_vals = fixed_index_vals,
            band_nums = band_nums,
            band_color_operator = band_color_operator,
            plot_kwargs = plot_kwargs
        )
    end
end

# Plot folded bands along a grid-basis aligned slice through the RBZ
function plot_bands_along_grid_slice_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS}, grid_index::Int;
    fixed_index_vals::Union{NTuple{N, Int}, Nothing} = nothing,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: ParallelogramGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "Natural-neighbor RBZ slice plotting is currently implemented " *
            "only for 2D systems."
        ))
    end

    @unpack momentum_grid, iorbs = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    grid_basis = get_grid_basis(momentum_grid)

    if !(1 <= grid_index <= length(momentum_indices))
        throw(ArgumentError(
            "grid_index = $grid_index is outside " *
            "1:$(length(momentum_indices))."
        ))
    end

    chosen_index = momentum_indices[grid_index]

    # Default to the gridpoint closest to Γ in every direction.
    if fixed_index_vals === nothing
        fixed_index_vals = Tuple(
            div(dim(curr_index) + 1, 2)
            for curr_index in momentum_indices
        )
    end

    #
    # Construct the same physical line that the unfolded slice uses.
    #
    # The chosen momentum coordinate is set to its central grid value;
    # fixed_index_vals determines all transverse coordinates.
    #
    chosen_center_val = div(dim(chosen_index) + 1, 2)

    reference_index_vals = ntuple(
        j -> j == grid_index ?
            chosen_center_val :
            fixed_index_vals[j],
        N
    )

    momentum_point_map = Dict(
        ik_vals => k
        for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
    )

    k_ref = momentum_point_map[reference_index_vals]

    slice_direction = grid_basis[grid_index]
    slice_direction /= norm(slice_direction)

    #
    # Fold and diagonalize H0.
    #
    folded_H0 = fold_full_tensor(
        problem,
        FullTensor{N}(problem.hamiltonian)
    )

    energies, wavefunctions, band_indices = diagonalize_folded_hamiltonian(problem, folded_H0)

    #
    # Use the same RBZ-point accessor as in the 3D folded-band plot.
    #
    reduced_k_points = get_RBZ_points(problem)

    num_kr = length(reduced_k_points)

    if num_kr != length(energies)
        throw(ErrorException(
            "RBZ point count does not match folded spectrum block count."
        ))
    end

    #
    # Convex RBZ boundary.
    #
    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    #
    # Parameterize the line as
    #
    #     k(s) = k_ref + s * slice_direction.
    #
    # Project the RBZ hull onto the line direction to obtain a range
    # guaranteed to cover the entire possible intersection.
    #
    hull_s_vals = [
        dot(k - k_ref, slice_direction)
        for k in hull_vertices
    ]

    s_grid = LinRange(
        minimum(hull_s_vals),
        maximum(hull_s_vals),
        interpolation_resolution
    )

    slice_k_points = [
        k_ref + s * slice_direction
        for s in s_grid
    ]

    #
    # Determine which requested bands to draw.
    #
    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(band_num -> !(1 <= band_num <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    all_kxs = [k[1] for k in reduced_k_points]
    all_kys = [k[2] for k in reduced_k_points]

    plt = plot()

    for band_num in band_nums
        #
        # A ragged folded problem can have this band at only a subset
        # of RBZ points.
        #
        has_band = [
            band_num <= length(energies[ikr])
            for ikr in eachindex(energies)
        ]

        valid_ikrs = findall(has_band)

        #
        # A 2D natural-neighbor interpolation requires enough scattered
        # points to form a 2D triangulation.
        #
        if length(valid_ikrs) < 3
            @warn(
                "Skipping band $band_num: it exists at only " *
                "$(length(valid_ikrs)) RBZ points."
            )
            continue
        end

        valid_kxs = [
            reduced_k_points[ikr][1]
            for ikr in valid_ikrs
        ]

        valid_kys = [
            reduced_k_points[ikr][2]
            for ikr in valid_ikrs
        ]

        valid_Es = [
            energies[ikr][band_num]
            for ikr in valid_ikrs
        ]

        energy_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_Es
        )

        #
        # Support interpolation prevents the energy interpolator from
        # bridging across regions where this local band does not exist.
        #
        support_itp = NaturalNeighbours.interpolate(
            all_kxs,
            all_kys,
            Float64.(has_band)
        )

        E_slice = fill(NaN, length(s_grid))

        #
        # Optional operator expectation values used for line coloring.
        #
        color_itp = nothing

        if band_color_operator !== nothing
            valid_colors = Float64[]

            orb_inds = Tuple(values(iorbs))

            for ikr in valid_ikrs
                iband = band_indices[ikr]

                ψ = wavefunctions[ikr] * onehot(iband => band_num)

                #
                # After removing iband, ψ carries:
                #
                #     (local ifold, iorbs...)
                #
                # Infer the local fold index as the one non-orbital index.
                #
                ifold = only(
                    i for i in inds(ψ)
                    if !(i in orb_inds)
                )

                #
                # band_color_operator acts on orbital space.
                # Promote it to folded space as identity in ifold.
                #
                folded_operator = band_color_operator * delta(ifold, prime(ifold))

                color_val = scalar( dag(prime(ψ)) * folded_operator * ψ)

                push!(valid_colors, real(color_val))
            end

            color_itp = NaturalNeighbours.interpolate(
                valid_kxs,
                valid_kys,
                valid_colors
            )
        end

        color_slice = band_color_operator === nothing ?
            nothing :
            fill(NaN, length(s_grid))

        for i in eachindex(slice_k_points)
            k = slice_k_points[i]

            #
            # Never extrapolate beyond the RBZ itself.
            #
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Require the complete local interpolation triangle to
            # contain this band.
            #
            support = support_itp(
                k[1],
                k[2];
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol = 1e-10)
            )
                continue
            end

            E_slice[i] = energy_itp(k[1], k[2])

            if color_slice !== nothing
                color_slice[i] = color_itp(k[1], k[2])
            end
        end

        if band_color_operator === nothing
            plot!(
                plt,
                s_grid,
                E_slice;
                label = "Band $band_num",
                plot_kwargs...
            )
        else
            plot!(
                plt,
                s_grid,
                E_slice;
                line_z = color_slice,
                label = "Band $band_num",
                plot_kwargs...
            )
        end
    end

    #
    # Keep approximately the same labeling convention as the unfolded
    # version. The horizontal axis is now a physical displacement along
    # the chosen grid-basis vector rather than a discrete momentum index.
    #
    basis_norms = [norm(μ) for μ in grid_basis]
    grid_dims = [dim(ikμ) for ikμ in momentum_indices]

    formatted_k_labels = [
        "kμ$i=$(@sprintf(
            "%.2G",
            (ikμ_val - (grid_μ_dim + 1) / 2) * μ_norm
        ))"
        for (
            i,
            (ikμ_val, μ_norm, grid_μ_dim)
        ) in enumerate(
            zip(
                fixed_index_vals,
                basis_norms,
                grid_dims
            )
        )
        if i != grid_index
    ]

    formatted_k_string = join(formatted_k_labels, ", ")

    if !haskey(plot_kwargs, :title)
        if isempty(formatted_k_string)
            title!(plt, "Folded bands through Γ")
        else
            title!(
                plt,
                "Folded bands along $formatted_k_string"
            )
        end
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k$grid_index")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    return plt
end

function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG, P, HT, MS},
    axis::TriangularAxis;
    unfolded::Bool = false,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if unfolded
        return plot_bands_along_grid_slice_unfolded(
            problem,
            axis;
            band_nums = band_nums,
            band_color_operator = band_color_operator,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_grid_slice_reduced(
            problem,
            axis;
            band_nums = band_nums,
            band_color_operator = band_color_operator,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_bands_along_grid_slice_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS},
    axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "Natural-neighbor RBZ slice plotting is currently implemented " *
            "only for 2D systems."
        ))
    end

    @unpack momentum_grid, iorbs = problem.settings

    #
    # Use the corresponding full-grid slice to determine the physical
    # direction associated with this TriangularAxis.
    #
    grid_slice = get_grid_slice(momentum_grid, axis)

    if length(grid_slice) < 2
        throw(ErrorException(
            "Cannot determine a slice direction from fewer than two grid points."
        ))
    end

    k_first = first(grid_slice)[3]
    k_last = last(grid_slice)[3]

    slice_direction = k_last - k_first
    slice_direction /= norm(slice_direction)

    # A TriangularAxis always describes an axis through Γ.
    k_ref = zero(k_first)

    #
    # Fold and diagonalize H0.
    #
    folded_H0 = fold_full_tensor(
        problem,
        FullTensor{N}(problem.hamiltonian)
    )

    energies, wavefunctions, band_indices =
        diagonalize_folded_hamiltonian(problem, folded_H0)

    reduced_k_points = get_RBZ_points(problem)

    num_kr = length(reduced_k_points)

    if num_kr != length(energies)
        throw(ErrorException(
            "RBZ point count does not match folded spectrum block count."
        ))
    end

    #
    # Determine the intersection of the requested axis with the RBZ.
    #
    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    hull_s_vals = [
        dot(k - k_ref, slice_direction)
        for k in hull_vertices
    ]

    s_grid = LinRange(
        minimum(hull_s_vals),
        maximum(hull_s_vals),
        interpolation_resolution
    )

    slice_k_points = [
        k_ref + s * slice_direction
        for s in s_grid
    ]

    #
    # Determine requested bands.
    #
    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(band_num -> !(1 <= band_num <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    all_kxs = [k[1] for k in reduced_k_points]
    all_kys = [k[2] for k in reduced_k_points]

    plt = plot()

    for band_num in band_nums
        #
        # Because the folded representation is ragged, this band may not
        # exist at every reduced momentum.
        #
        has_band = [
            band_num <= length(energies[ikr])
            for ikr in eachindex(energies)
        ]

        valid_ikrs = findall(has_band)

        if length(valid_ikrs) < 3
            @warn(
                "Skipping band $band_num: it exists at only " *
                "$(length(valid_ikrs)) RBZ points."
            )
            continue
        end

        valid_kxs = [
            reduced_k_points[ikr][1]
            for ikr in valid_ikrs
        ]

        valid_kys = [
            reduced_k_points[ikr][2]
            for ikr in valid_ikrs
        ]

        valid_Es = [
            energies[ikr][band_num]
            for ikr in valid_ikrs
        ]

        energy_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_Es
        )

        #
        # Prevent interpolation through regions where the local ragged
        # block does not contain this band.
        #
        support_itp = NaturalNeighbours.interpolate(
            all_kxs,
            all_kys,
            Float64.(has_band)
        )

        E_slice = fill(NaN, length(s_grid))

        #
        # Optional operator expectation values for line coloring.
        #
        color_itp = nothing

        if band_color_operator !== nothing
            valid_colors = Float64[]

            orb_inds = Tuple(values(iorbs))

            for ikr in valid_ikrs
                iband = band_indices[ikr]

                ψ = wavefunctions[ikr] * onehot(iband => band_num)

                # ψ now carries the local folding index and orbital indices.
                ifold = only(
                    i for i in inds(ψ)
                    if !(i in orb_inds)
                )

                folded_operator =
                    band_color_operator * delta(ifold, prime(ifold))

                color_val =
                    scalar(dag(prime(ψ)) * folded_operator * ψ)

                push!(valid_colors, real(color_val))
            end

            color_itp = NaturalNeighbours.interpolate(
                valid_kxs,
                valid_kys,
                valid_colors
            )
        end

        color_slice = band_color_operator === nothing ?
            nothing :
            fill(NaN, length(s_grid))

        for i in eachindex(slice_k_points)
            k = slice_k_points[i]

            # Do not extrapolate beyond the reduced Brillouin zone.
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Require the complete local interpolation triangle to contain
            # this band.
            #
            support = support_itp(
                k[1],
                k[2];
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol = 1e-10)
            )
                continue
            end

            E_slice[i] = energy_itp(k[1], k[2])

            if color_slice !== nothing
                color_slice[i] = color_itp(k[1], k[2])
            end
        end

        if band_color_operator === nothing
            plot!(
                plt,
                s_grid,
                E_slice;
                label = "Band $band_num",
                plot_kwargs...
            )
        else
            plot!(
                plt,
                s_grid,
                E_slice;
                line_z = color_slice,
                label = "Band $band_num",
                plot_kwargs...
            )
        end
    end

    if !haskey(plot_kwargs, :title)
        title!(plt, "Folded bands along $axis")
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    return plt
end

function plot_bands_along_direction(
    problem::HFProblem{D, N, MG, P, HT, MS}, direction;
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
            problem, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_direction_reduced(
            problem, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

# Plot folded bands along an arbitrary straight line through the RBZ.
# The slice is parameterized as
#     k(s) = offset * n̂ + s * d̂
# where `d̂` is the normalized `direction`, and
#     n̂ = (d̂_y, -d̂_x)
# so that `d̂` is 90 degrees counterclockwise from the positive offset
# direction `n̂`.
# Bands are numbered locally by increasing energy within each folded block.
# Because the folded Hilbert-space dimension may vary across the RBZ, a given
# band may exist only over part of the RBZ; undefined sections are left as NaN.
function plot_bands_along_direction_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS}, direction;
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
            "`plot_bands_along_direction_reduced` is currently implemented " *
            "only for 2D systems."
        ))
    end

    # ---------------------------------------------------------------
    # Parse and normalize the direction
    # ---------------------------------------------------------------

    direction_vals = try
        collect(direction)
    catch
        throw(ArgumentError(
            "`direction` must be convertible to a two-component vector."
        ))
    end

    if length(direction_vals) != 2
        throw(ArgumentError(
            "`direction` must have exactly two components."
        ))
    end

    direction_vec = SVector{2, Float64}(
        direction_vals[1],
        direction_vals[2]
    )

    direction_norm = norm(direction_vec)

    if iszero(direction_norm)
        throw(ArgumentError(
            "`direction` must be nonzero."
        ))
    end

    direction_hat = direction_vec / direction_norm

    # Positive offset direction:
    #
    #     n̂ = (dy, -dx)
    #
    # so rotating n̂ counterclockwise by 90° gives d̂.
    offset_hat = SVector(
        direction_hat[2],
        -direction_hat[1]
    )

    k_offset = Float64(offset) * offset_hat

    # ---------------------------------------------------------------
    # Fold and diagonalize H₀
    # ---------------------------------------------------------------

    folded_H = fold_full_tensor(
        problem,
        FullTensor{N}(problem.hamiltonian)
    )

    energies, _, _ =
        diagonalize_folded_hamiltonian(problem, folded_H)

    #
    # There is no global ikr index under the current convention.
    # Ordering of these arrays is simply the ordering of the local RBZ
    # blocks.
    #
    reduced_k_points = get_RBZ_points(problem)
    folding_indices = get_folding_indices(problem)

    num_blocks = length(reduced_k_points)

    if length(energies) != num_blocks ||
       length(folding_indices) != num_blocks
        throw(ErrorException(
            "RBZ points, folding-index blocks, and folded energies " *
            "have inconsistent lengths."
        ))
    end

    # ---------------------------------------------------------------
    # RBZ geometry
    # ---------------------------------------------------------------

    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    #
    # Parameterize the requested line by physical distance s along d̂.
    #
    # Projecting all hull vertices onto d̂ gives an interval guaranteed
    # to contain the line/RBZ intersection. Points not actually inside
    # the hull will subsequently remain NaN.
    #
    hull_s_vals = [
        dot(k - k_offset, direction_hat)
        for k in hull_vertices
    ]

    s_grid = LinRange(
        minimum(hull_s_vals),
        maximum(hull_s_vals),
        interpolation_resolution
    )

    slice_k_points = [
        k_offset + s * direction_hat
        for s in s_grid
    ]

    all_kxs = [k[1] for k in reduced_k_points]
    all_kys = [k[2] for k in reduced_k_points]

    # ---------------------------------------------------------------
    # Band selection
    # ---------------------------------------------------------------

    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(b -> !(1 <= b <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    plt = plot()

    # ---------------------------------------------------------------
    # Interpolate each local folded band onto the requested slice
    # ---------------------------------------------------------------

    for band_num in band_nums

        #
        # A local folded block may not contain this many bands.
        #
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

        #
        # Smooth energy interpolation using only points where the band
        # exists.
        #
        energy_itp = NaturalNeighbours.interpolate(
            valid_kxs,
            valid_kys,
            valid_Es
        )

        #
        # Separate support interpolation over all RBZ points.
        #
        # With Triangle interpolation, support == 1 only in triangles
        # whose vertices all possess this band.
        #
        support_itp = NaturalNeighbours.interpolate(
            all_kxs,
            all_kys,
            Float64.(has_band)
        )

        E_slice = fill(NaN, length(s_grid))

        for i in eachindex(slice_k_points)
            k = slice_k_points[i]

            #
            # Never extrapolate outside the RBZ.
            #
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Do not bridge across regions in which this particular
            # folded band is undefined.
            #
            support = support_itp(
                k[1],
                k[2];
                method = NaturalNeighbours.Triangle()
            )

            if !(
                isfinite(support) &&
                isapprox(support, 1.0; atol = 1e-10)
            )
                continue
            end

            E_slice[i] = energy_itp(k[1], k[2])
        end

        plot!(
            plt,
            s_grid,
            E_slice;
            label = "Band $band_num",
            plot_kwargs...
        )
    end

    # ---------------------------------------------------------------
    # Labels
    # ---------------------------------------------------------------

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        direction_string = @sprintf(
            "(%.3G, %.3G)",
            direction_hat[1],
            direction_hat[2]
        )

        title!(
            plt,
            "Reduced-zone bands along direction $direction_string, " *
            "offset = $(@sprintf("%.3G", offset))"
        )
    end

    return plt
end

function plot_bands_along_kaxis(
    problem::HFProblem{D, N, MG, P, HT, MS}, kaxis::Int;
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
            problem, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_bands_along_direction_reduced(
            problem, direction;
            offset = offset,
            band_nums = band_nums,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG, P, HT, MS};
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
            problem;
            band_num = band_num,
            plot_kwargs = plot_kwargs
        )
    else
        return plot_3d_band_structure_reduced(
            problem;
            band_num = band_num,
            interpolation_resolution = interpolation_resolution,
            plot_kwargs = plot_kwargs
        )
    end
end

function plot_3d_band_structure_reduced(
    problem::HFProblem{D, N, MG, P, HT, MS};
    band_num::Int = 1,
    interpolation_resolution::Int = 100,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    if D != 2
        throw(ErrorException(
            "3D band plotting is only implemented for 2D systems."
        ))
    end

    #
    # Fold the bare Hamiltonian into the local RBZ/folding representation.
    #
    H0_full = FullTensor{N}(problem.hamiltonian)
    folded_H0 = fold_full_tensor(problem, H0_full)

    #
    # For each reduced momentum ikr:
    #
    #   energies[ikr]      :: Vector{Float64}
    #   wavefunctions[ikr] :: ITensor
    #   band_indices[ikr]  :: Index
    #
    # The energies are already sorted in ascending energy.
    #
    energies, _, band_indices = diagonalize_folded_hamiltonian(problem, folded_H0)

    reduced_k_points = get_RBZ_points(problem)

    has_band = [
        band_num <= dim(band_indices[kr_idx])
        for kr_idx in eachindex(reduced_k_points)
    ]

    # Coordinates of every RBZ point.
    all_kxs = [kr[1] for kr in reduced_k_points]
    all_kys = [kr[2] for kr in reduced_k_points]

    # Coordinates/energies only where this band actually exists.
    valid_kr_idxs = findall(has_band)

    valid_kxs = [reduced_k_points[ikr_idx][1] for ikr_idx in valid_kr_idxs]
    valid_kys = [reduced_k_points[ikr_idx][2] for ikr_idx in valid_kr_idxs]
    valid_Es  = [energies[ikr_idx][band_num] for ikr_idx in valid_kr_idxs]

    if isempty(valid_kr_idxs)
        throw(ArgumentError(
            "Band $band_num does not exist at any reduced momentum point."
        ))
    end

    #
    # Smooth interpolation of the energy itself.
    #
    energy_itp = NaturalNeighbours.interpolate(
        valid_kxs,
        valid_kys,
        valid_Es
    )

    #
    # Piecewise-linear interpolation of band existence.
    #
    # 1.0 = band exists
    # 0.0 = band does not exist
    #
    support_itp = NaturalNeighbours.interpolate(
        all_kxs,
        all_kys,
        Float64.(has_band)
    )

    # Convex hull of the RBZ points
    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    min_kx, max_kx = extrema(all_kxs)
    min_ky, max_ky = extrema(all_kys)

    kx_grid = LinRange(min_kx, max_kx, interpolation_resolution)
    ky_grid = LinRange(min_ky, max_ky, interpolation_resolution)

    E_grid = fill(NaN, length(ky_grid), length(kx_grid))

    for (ky_idx, ky) in enumerate(ky_grid)
        for (kx_idx, kx) in enumerate(kx_grid)

            k = [kx, ky]
            # Outside RBZ hull -> always NaN
            if !(k ∈ hull_polygon)
                continue
            end

            #
            # Triangle interpolation of a 0/1 quantity has value exactly 1
            # only inside triangles whose three vertices all have this band.
            #
            support = support_itp(
                kx,
                ky;
                method = NaturalNeighbours.Triangle()
            )

            if isfinite(support) && isapprox(support, 1.0; atol=1e-10)
                E_grid[ky_idx, kx_idx] = energy_itp(kx, ky)
            end
        end
    end

    plt = plot(; legend=false)

    surface!(
        plt,
        kx_grid,
        ky_grid,
        E_grid;
        plot_kwargs...
    )

    xlabel!(plt, "kₓ")
    ylabel!(plt, "kᵧ")
    zlabel!(plt, "Energy")
    title!(plt, "Reduced-BZ band $band_num")

    return plt
end


# Plot a noninteracting band of a folded-momentum problem in the original FBZ.

# Although `problem` uses `FoldedMomentum`, the noninteracting Hamiltonian is
# translationally invariant and `get_noninteracting_bands(problem)` is indexed
# by the original momentum indices. Thus the natural "unwrapped" band index is
# the ordinary FBZ band index:

#     band_num = n  =>  nth-lowest eigenvalue of H₀(k) at each full momentum k.

# This convention is independent of the chosen folding vectors and gives the
# natural reference spectrum for comparison with an unfolded interacting
# spectrum.
function plot_3d_band_structure_unfolded(
    problem::HFProblem{D, N, MG, P, HT, MS};
    band_num::Int = 1,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: ParallelogramGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)

    if length(momentum_indices) != 2
        throw(ErrorException(
            "3D band plotting is only implemented for 2D systems."
        ))
    end

    ik1, ik2 = momentum_indices

    #
    # This is intentionally the ORIGINAL-BZ spectrum.
    #
    # For a translationally invariant H₀, unwrapping the folded problem
    # must reproduce exactly these bands.
    #
    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, momentum_indices)

    if !(1 <= band_num <= dim(iband))
        throw(ArgumentError(
            "band_num = $band_num is outside the available FBZ band range " *
            "1:$(dim(iband))."
        ))
    end

    #
    # Use the same grid-basis coordinates as the ordinary FBZ 3D plot.
    #
    # These are coordinates along the two parallelogram-grid basis
    # directions; the basis vectors need not be Cartesian-axis aligned.
    #
    grid_basis = get_grid_basis(momentum_grid)

    k1_basis_norm = norm(grid_basis[1])
    k2_basis_norm = norm(grid_basis[2])

    k1_grid = [
        (i - dim(ik1) / 2 - 1) * k1_basis_norm
        for i in eachval(ik1)
    ]

    k2_grid = [
        (i - dim(ik2) / 2 - 1) * k2_basis_norm
        for i in eachval(ik2)
    ]

    #
    # Plots.surface(x, y, Z) expects
    #
    #     Z[iy, ix]
    #
    # so the first dimension corresponds to k2 and the second to k1.
    #
    E_grid = fill(NaN, dim(ik2), dim(ik1))

    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        ik1_val, ik2_val = ik_vals

        E_grid[ik2_val, ik1_val] = real(
            energies[
                ik1   => ik1_val,
                ik2   => ik2_val,
                iband => band_num
            ]
        )
    end

    plt = surface(
        k1_grid,
        k2_grid,
        E_grid;
        legend = false,
        plot_kwargs...
    )

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k1")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "k2")
    end

    if !haskey(plot_kwargs, :zlabel)
        zlabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(plt, "Noninteracting FBZ band $band_num")
    end

    return plt
end
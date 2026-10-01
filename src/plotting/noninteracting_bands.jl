using Plots, ITensors, Parameters, Printf, StaticArrays, ScatteredInterpolation
using ..BandHartreeFock: ParallelogramGrid
# using .Utils: get_noninteracting_bands, get_noninteracting_spectrum_at_k, find_μ, n_F, get_momentum_gridpoints
using .Utils
using .Analysis
using .Analysis: BandSelection, compute_multiplet_indices

# Plot without interpolation when slice aligns with gridpoints
function plot_bands_along_slice_aligned(
    problem::HFProblem{D, N}, ik_slice::Vector{NTuple{N, Int}};
    plot_kwargs::NamedTuple=NamedTuple(),
    horiz_axis_vals::AbstractVector = 1:length(ik_slice),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing
) where {D, N}
    @unpack iorbs, = problem.settings
    iorbs_p = map(prime, iorbs)

    energy_list = [get_noninteracting_spectrum_at_k(problem, ik_vals) for ik_vals in ik_slice]
    wv_list = [get_noninteracting_state_at_k(problem, ik_vals) for ik_vals in ik_slice]
    bands = transpose(reduce(hcat, energy_list))
    if band_nums === nothing
        filtered_bands = bands
    else
        filtered_bands = bands[:, band_nums]
    end

    if band_color_operator !== nothing
        if length(commoninds(band_color_operator, (iorbs..., iorbs_p...))) != 2*length(iorbs)
            throw(ErrorException("Band color operator is missing indices"))
        end

        if length(inds(band_color_operator)) > 2*length(iorbs)
            throw(ErrorException("Band color operator has too many indices"))
        end

        orb_wvs = [
            [
                tens * onehot(iband => iband_val)
                for iband_val in eachval(iband)
            ]
            for tens in wv_list
        ]

        z_vals = [
            [
                real(scalar(
                    orb_wv * band_color_operator * conj(replaceinds(orb_wv, (iorbs...,), (iorbs_p...,)))
                ))
                for orb_wv in orb_wv_list
            ]
            for orb_wv_list in orb_wvs
        ]

        line_z = stack(z_vals, dims=1)
    else
        line_z = nothing
    end

    bandplot = plot(
        horiz_axis_vals,
        filtered_bands;
        legends=false, c=:red, ylabel="Energy",
        title="Bands along slice", line_z=line_z,
        plot_kwargs...
    )
    return bandplot
end

function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG, P, HT, MS}, grid_index::Int;
    fixed_index_vals::Union{NTuple{N, Int}, Nothing} = nothing,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where {
    D, N,
    MG <: ParallelogramGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    return plot_bands_along_grid_slice_unfolded(
        problem, grid_index;
        fixed_index_vals = fixed_index_vals,
        band_nums = band_nums,
        band_color_operator = band_color_operator,
        plot_kwargs = plot_kwargs
    )
end

# Plot along a grid-basis aligned slice
function plot_bands_along_grid_slice_unfolded(
    problem::HFProblem{D, N, MG}, grid_index::Int;
    fixed_index_vals::Union{NTuple{N, Int}, Nothing} = nothing,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: ParallelogramGrid}
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    chosen_index = momentum_indices[grid_index]
    grid_basis = get_grid_basis(momentum_grid)
    basis_norms = [norm(μ) for μ in grid_basis]
    chosen_basis_norm = basis_norms[grid_index]
    chosen_slice_grid = [(ik_val - dim(chosen_index)/2 - 1) * chosen_basis_norm for ik_val in eachval(chosen_index)]

    # Default to halfway along each index (closest gridpoint to Γ point)
    if fixed_index_vals === nothing
        fixed_index_vals = Tuple(div(dim(curr_index) + 1, 2) for curr_index in momentum_indices)
    end
    ik_slice = [
        ntuple(
            j -> j == grid_index ? i : fixed_index_vals[j],
            length(momentum_indices)
        )
        for i in eachval(chosen_index)
    ]

    plot_result = plot_bands_along_slice_aligned(
        problem, ik_slice;
        plot_kwargs=plot_kwargs,
        band_nums=band_nums,
        horiz_axis_vals=chosen_slice_grid,
        band_color_operator=band_color_operator
    )
        
    grid_dims = [dim(ikμ) for ikμ in momentum_indices]
    formatted_k_labels = [
        "kμ$i=$(@sprintf("%.2G", (ikμ_val - (grid_μ_dim + 1)/2) * μ_norm))"
        for (i, (ikμ_val, μ_norm, grid_μ_dim)) in enumerate(zip(fixed_index_vals, basis_norms, grid_dims))
        if i !== grid_index
    ]
    formatted_k_string = join(formatted_k_labels, ", ")

    if !haskey(plot_kwargs, :title)
        title!(plot_result, "Bands along $formatted_k_string")
    end
    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plot_result, "ik$grid_index")
    end

    return plot_result
end

function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG},
    axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {D, N, MG <: TriangularGrid}
    return plot_bands_along_grid_slice_unfolded(
        problem, axis;
        band_nums = band_nums,
        band_color_operator = band_color_operator,
        plot_kwargs = plot_kwargs
    )
end

function plot_bands_along_grid_slice_unfolded(
    problem::HFProblem{D, N, MG, P, HT, MS},
    axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, = problem.settings

    grid_slice = get_grid_slice(momentum_grid, axis)

    ik_slice = [
        ik_vals
        for (_, ik_vals, _) in grid_slice
    ]

    if length(grid_slice) < 2
        throw(ErrorException(
            "Cannot determine a slice direction from fewer than two grid points."
        ))
    end

    k_first = first(grid_slice)[3]
    k_last = last(grid_slice)[3]

    slice_direction = k_last - k_first
    slice_direction_normalized /= norm(slice_direction)

    #
    # Signed physical displacement along the requested axis.
    #
    horiz_axis_vals = [
        dot(k, slice_direction_normalized)
        for (_, _, k) in grid_slice
    ]

    plot_result = plot_bands_along_slice_aligned(
        problem,
        ik_slice;
        plot_kwargs = plot_kwargs,
        band_nums = band_nums,
        horiz_axis_vals = horiz_axis_vals,
        band_color_operator = band_color_operator
    )

    if !haskey(plot_kwargs, :title)
        title!(plot_result, "Bands along $axis")
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plot_result, "k∥")
    end

    return plot_result
end

function plot_bands_along_direction(
    problem::HFProblem{D, N, MG, P, HT, MS}, direction;
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    return plot_bands_along_direction_unfolded(
        problem, direction;
        offset = offset,
        band_nums = band_nums,
        interpolation_resolution = interpolation_resolution,
        plot_kwargs = plot_kwargs
    )
end

# Plot UniformMomentum bands along an arbitrary straight line in 2D k-space.
# `direction` specifies the positive direction along the plotted slice and may
# be any iterable object convertible to a 2D vector, such as a tuple, Vector,
# or SVector.
# The slice is
#     k(s) = offset * n̂ + s * d̂
# where d̂ is the normalized `direction` and n̂ is chosen so that d̂ is
# 90 degrees counterclockwise from n̂. Thus, for
#     d̂ = (dx, dy),
# the positive offset direction is
#     n̂ = (dy, -dx).
# `offset = 0` therefore gives a slice through Γ
function plot_bands_along_direction_unfolded(
    problem::HFProblem{D, N, MG},
    direction;
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, MG <: MomentumGrid
}
    if D != 2
        throw(ErrorException(
            "`plot_bands_along_direction` is currently implemented only " *
            "for 2D systems."
        ))
    end

    #
    # Accept tuples, Vectors, SVectors, etc.
    #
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

    #
    # Positive offset direction.
    #
    # If d̂ = (dx, dy), then
    #
    #     n̂ = (dy, -dx),
    #
    # so rotating n̂ 90 degrees counterclockwise gives d̂.
    #
    offset_hat = SVector(
        direction_hat[2],
        -direction_hat[1]
    )

    k_offset = Float64(offset) * offset_hat

    @unpack momentum_grid = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, momentum_indices)

    if band_nums === nothing
        band_nums = collect(eachval(iband))
    elseif any(b -> !(1 <= b <= dim(iband)), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $(dim(iband))."
        ))
    end

    #
    # Actual physical momentum points.
    #
    momentum_gridpoints = get_momentum_gridpoints(momentum_grid)
    k_points = [k for (_, k) in momentum_gridpoints]

    kxs = [k[1] for k in k_points]
    kys = [k[2] for k in k_points]

    #
    # Restrict interpolation to the convex hull of the momentum grid.
    #
    hull_vertices = convex_hull(k_points)
    hull_polygon = VPolygon(hull_vertices)

    #
    # Parameterize the line as
    #
    #     k(s) = k_offset + s * direction_hat.
    #
    # Project the hull onto the line direction to get a range guaranteed
    # to contain the entire possible intersection with the hull.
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

    plt = plot()

    for band_num in band_nums
        E_vals = Float64[]

        for (ik_vals, _) in momentum_gridpoints
            momentum_pairs = ntuple(
                μ -> momentum_indices[μ] => ik_vals[μ],
                N
            )

            push!(
                E_vals,
                real(energies[
                    momentum_pairs...,
                    iband => band_num
                ])
            )
        end

        #
        # Natural-neighbor interpolation from the actual 2D momentum grid.
        #
        itp = NaturalNeighbours.interpolate(
            kxs,
            kys,
            E_vals
        )

        #
        # Outside the actual momentum-grid hull, leave the line undefined.
        #
        E_slice = [
            k ∈ hull_polygon ?
                itp(k[1], k[2]) :
                NaN
            for k in slice_k_points
        ]

        plot!(
            plt,
            s_grid,
            E_slice;
            label = "Band $band_num",
            plot_kwargs...
        )
    end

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
            "Bands along direction $direction_string, offset = " *
            @sprintf("%.3G", offset)
        )
    end

    return plt
end


function plot_bands_along_kaxis(
    problem::HFProblem{D, N, MG, P, HT, MS}, kaxis::Int;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
)  where {
    D, N,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    if !(1 <= kaxis <= D)
        throw(ArgumentError(
            "kaxis = $kaxis must lie between 1 and $D."
        ))
    end

    direction = SVector{D, Float64}(
        ntuple(i -> i == kaxis ? 1.0 : 0.0, D)
    )

    return plot_bands_along_direction_unfolded(
        problem, direction;
        offset = offset,
        band_nums = band_nums,
        interpolation_resolution = interpolation_resolution,
        plot_kwargs = plot_kwargs
    )
end

function plot_3d_band_structure(
    problem::HFProblem;
    band_num::Int64 = 1,
    extrapolate::Bool = true,
    plot_kwargs::NamedTuple=NamedTuple()
)
    # kx and ky are shorthand for k1 and k2 along the momentum grid
    # They are not necessarily axis-aligned
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("3D band plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    if momentum_grid isa ParallelogramGrid
        grid_basis = get_grid_basis(momentum_grid)
        orthog = all(
            dot(grid_basis[i], grid_basis[j])/(norm(grid_basis[i]) * norm(grid_basis[j])) < 1e-2
            for i in eachindex(grid_basis) for j in i+1:length(grid_basis)
        )
        if orthog
            return plot_3d_band_structure_orthog(problem; band_num=band_num, plot_kwargs=plot_kwargs)
        end
    end

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, momentum_indices)

    plt = plot(; legend=false)

    # Collect original computed gridpoints
    kxs = Float64[]
    kys = Float64[]
    Es = Float64[]

    wrapped_kxs = Float64[]
    wrapped_kys = Float64[]
    wrapped_Es = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        energy_val = energies[
            ikx => ikx_val,
            iky => iky_val,
            iband => band_num
        ]
        push!(Es, energy_val)

        # Keep neighboring BZs so interpolation at edges doesn't fail
        if momentum_grid.domain isa LatticeBZ
            reciprocal_basis = momentum_grid.domain.reciprocal_basis
            wrapped_p1 = [kx, ky] + reciprocal_basis[1]
            wrapped_m1 = [kx, ky] - reciprocal_basis[1]
            wrapped_p2 = [kx, ky] + reciprocal_basis[2]
            wrapped_m2 = [kx, ky] - reciprocal_basis[2]

            push!(wrapped_kxs, wrapped_p1[1])
            push!(wrapped_kxs, wrapped_m1[1])
            push!(wrapped_kxs, wrapped_p2[1])
            push!(wrapped_kxs, wrapped_m2[1])

            
            push!(wrapped_kys, wrapped_p1[2])
            push!(wrapped_kys, wrapped_m1[2])
            push!(wrapped_kys, wrapped_p2[2])
            push!(wrapped_kys, wrapped_m2[2])
            
            push!(wrapped_Es, energy_val)
            push!(wrapped_Es, energy_val)
            push!(wrapped_Es, energy_val)
            push!(wrapped_Es, energy_val)
        end
    end

    # Built interpolated gridpoints for the plot
    itp = interpolate(
        ScatteredInterpolation.Gaussian(10),
        hcat([kxs..., wrapped_kxs...], [kys..., wrapped_kys...])',
        [Es..., wrapped_Es...]
    )

    # pts = Meshes.Point.(kxs, kys)
    # hull = convexhull(pts)

    kx_grid = sort(unique(kxs))
    ky_grid = sort(unique(kys))
    E_interps = fill(NaN, length(ky_grid), length(kx_grid))

    for (kx_idx, kx) in enumerate(kx_grid), (ky_idx, ky) in enumerate(ky_grid)
        if momentum_grid.domain isa LatticeBZ
            wrapped_kpoint = wrap_to_BZ((@SVector [kx, ky]), momentum_grid.domain)
            if !all(isapprox.(wrapped_kpoint, [kx, ky])) && !extrapolate
                continue
            end
        end

        # Transpose matrix to match plot convention
        interpolated_E = evaluate(itp, [kx, ky])[1]
        if isnan(interpolated_E)
            println("Interpolation failure: ($kx_idx, $ky_idx) at ($kx, ky)")
        end
        E_interps[ky_idx, kx_idx] = interpolated_E
    end

    surface!(
        kx_grid,
        ky_grid,
        E_interps;
        plot_kwargs...
    )

    xlabel!(plt, "k1")
    ylabel!(plt, "k2")
    zlabel!(plt, "Energy")
    title!(plt, "Band $band_num")

    return plt
end

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG};
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple = NamedTuple()
) where {D, N, MG <: TriangularGrid}

    @unpack momentum_grid = problem.settings

    ik, = get_momentum_indices(momentum_grid)

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ik,))

    # Extract the energy at every triangular-grid point.
    band_energies = [
        energies[
            ik => grid_idx,
            iband => band_num
        ]
        for grid_idx in 1:length(momentum_grid.grid_k_points)
    ]

    # Bounding box of the triangular momentum grid.
    kxs = first.(momentum_grid.grid_k_points)
    kys = last.(momentum_grid.grid_k_points)

    kx_min, kx_max = extrema(kxs)
    ky_min, ky_max = extrema(kys)

    # 100 × 100 rectangular interpolation grid.
    kx_grid = collect(range(kx_min, kx_max; length=100))
    ky_grid = collect(range(ky_min, ky_max; length=100))

    E_grid = Matrix{Float64}(undef, length(ky_grid), length(kx_grid))

    for (iy, ky) in enumerate(ky_grid)
        for (ix, kx) in enumerate(kx_grid)
            target = SVector(kx, ky)

            E_grid[iy, ix] = interpolate_triangular_grid(
                momentum_grid,
                band_energies,
                target
            )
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

    xlabel!(plt, "k1")
    ylabel!(plt, "k2")
    zlabel!(plt, "Energy")
    title!(plt, "Band $band_num")

    return plt
end

# Special case when grid basis is orthogonal, skips interpolation
function plot_3d_band_structure_orthog(
    problem::HFProblem{D, N, MG};
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: ParallelogramGrid}
    # kx and ky are shorthand for k1 and k2 along the momentum grid
    # They are not necessarily axis-aligned
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("3D band plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, momentum_indices)

    plt = plot(; legend=false)

    grid_basis = get_grid_basis(momentum_grid)
    kx_basis_norm = norm(grid_basis[1])
    ky_basis_norm = norm(grid_basis[2])
    kx_grid = [(i - dim(ikx)/2 - 1) * kx_basis_norm for i in eachval(ikx)]
    ky_grid = [(i - dim(iky)/2 - 1) * ky_basis_norm for i in eachval(iky)]

    E = zeros(dim(ikx), dim(iky))
    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals

        E[ikx_val, iky_val] = energies[
            ikx => ikx_val,
            iky => iky_val,
            iband => band_num
        ]
    end

    surface!(
        kx_grid,
        ky_grid,
        E;
        plot_kwargs...
    )

    xlabel!(plt, "k1")
    ylabel!(plt, "k2")
    zlabel!(plt, "Energy")
    title!(plt, "Band $band_num")

    return plt
end

function plot_berry_curvature(
    problem::HFProblem;
    band_selection::BandSelection = FixedBandSelection([1]),
    plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("Berry curvature plotting is only implemented for 2D systems."))
    end

    _, field_matrix = compute_chern_number(problem, band_selection)

    plt = plot(; legend=false)

    # Collect original computed gridpoints
    kxs = Float64[]
    kys = Float64[]
    fields = Float64[]

    wrapped_kxs = Float64[]
    wrapped_kys = Float64[]
    wrapped_fields = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        if ikx_val > size(field_matrix)[1] || iky_val > size(field_matrix)[2]
            continue
        end

        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        field_val = field_matrix[ikx_val, iky_val]
        push!(fields, field_val)

        # Keep neighboring BZs so interpolation at edges doesn't fail
        if momentum_grid.domain isa LatticeBZ
            reciprocal_basis = momentum_grid.domain.reciprocal_basis
            wrapped_p1 = [kx, ky] + reciprocal_basis[1]
            wrapped_m1 = [kx, ky] - reciprocal_basis[1]
            wrapped_p2 = [kx, ky] + reciprocal_basis[2]
            wrapped_m2 = [kx, ky] - reciprocal_basis[2]

            push!(wrapped_kxs, wrapped_p1[1])
            push!(wrapped_kxs, wrapped_m1[1])
            push!(wrapped_kxs, wrapped_p2[1])
            push!(wrapped_kxs, wrapped_m2[1])

            
            push!(wrapped_kys, wrapped_p1[2])
            push!(wrapped_kys, wrapped_m1[2])
            push!(wrapped_kys, wrapped_p2[2])
            push!(wrapped_kys, wrapped_m2[2])
            
            push!(wrapped_fields, field_val)
            push!(wrapped_fields, field_val)
            push!(wrapped_fields, field_val)
            push!(wrapped_fields, field_val)
        end
    end

    # Build interpolated gridpoints for the plot
    itp = interpolate(
        ScatteredInterpolation.Gaussian(10),
        hcat([kxs..., wrapped_kxs...], [kys..., wrapped_kys...])',
        [fields..., wrapped_fields...]
    )
    # itp = interpolate(
    #     ScatteredInterpolation.Gaussian(10),
    #     hcat(kxs, kys)',
    #     fields
    # )

    # pts = Meshes.Point.(kxs, kys)
    # hull = convexhull(pts)

    kx_grid = sort(unique(kxs))
    ky_grid = sort(unique(kys))
    field_interps = fill(NaN, length(ky_grid), length(kx_grid))

    for (kx_idx, kx) in enumerate(kx_grid), (ky_idx, ky) in enumerate(ky_grid)
        wrapped_kpoint = wrap_to_BZ((@SVector [kx, ky]), momentum_grid.domain)
        if !all(isapprox.(wrapped_kpoint, [kx, ky]))
            continue
        end

        # Transpose matrix to match plot convention
        interpolated_field = evaluate(itp, [kx, ky])[1]
        if isnan(interpolated_field)
            # println("Interpolation failure: ($kx_idx, $ky_idx) at ($kx, $ky)")
        end
        field_interps[ky_idx, kx_idx] = interpolated_field
    end

    heatmap!(
        kx_grid,
        ky_grid,
        field_interps;
        plot_kwargs...
    )

    band_nums = compute_multiplet_indices(problem, band_selection)
    band_nums_str = join(band_nums, ",")

    xlabel!(plt, "k1")
    ylabel!(plt, "k2")
    title!(plt, "Berry Curvature: Bands $band_nums_str")

    return plt
end

function plot_simple_berry_curvature(
    problem::HFProblem;
    band_selection::BandSelection = FixedBandSelection([1]),
    plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("3D band plotting is only implemented for 2D systems."))
    end

    _, field_matrix = compute_chern_number(problem, band_selection)

    plt = plot(; legend=false)

    heatmap!(
        field_matrix;
        plot_kwargs...
    )

    band_nums = compute_multiplet_indices(problem, band_selection)
    band_nums_str = join(band_nums, ",")

    xlabel!(plt, "k1")
    ylabel!(plt, "k2")
    title!(plt, "Berry Curvature: Bands $band_nums_str")

    return plt
end
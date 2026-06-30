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

# Plot along a grid-basis aligned slice
function plot_bands_along_grid_slice(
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
    problem::HFProblem{D, N, MG}, grid_index::Int;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, = problem.settings

    if grid_index <= 0 || grid_index > 3
        throw(ErrorException("Invalid grid index $grid_index, valid values are 1, 2, 3"))
    end

    num_layers = momentum_grid.num_layers

    # grid_index specifies which of 3 directions the slice goes along
    ik_slice_1 = [
        (4 + grid_index + 3 * layer_length * (layer_length - 1),)
        for layer_length in 1:num_layers
    ]
    ik_slice_2 = [
        (1 + grid_index + 3 * layer_length * (layer_length - 1),)
        for layer_length in 1:num_layers
    ]
    ik_slice = [
        reverse(ik_slice_1)...,
        (1,),
        ik_slice_2...
    ]

    horiz_axis_vals = [
        point_num * momentum_grid.k_spacing
        for point_num in -num_layers:num_layers
    ]

    plot_result = plot_bands_along_slice_aligned(
        problem, ik_slice;
        plot_kwargs=plot_kwargs,
        band_nums=band_nums,
        horiz_axis_vals=horiz_axis_vals,
        band_color_operator=band_color_operator
    )

    if !haskey(plot_kwargs, :title)
        title!(plot_result, "Bands along $grid_index slice")
    end
    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plot_result, "ik$grid_index")
    end

    return plot_result
end

# TODO: fix
function plot_bands_along_kaxis(
    problem::HFProblem{D, N}, k_dir::Base.AbstractVecOrTuple;
    plot_kwargs::NamedTuple=NamedTuple(),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing
) where {D, N}
    @unpack momentum_grid, = problem.settings

    if length(k_dir) !== D
        throw(ErrorException("k_dir dimension does not match dimension of problem"))
    end

    parallel_basis_index = findfirst(
        grid_basis_vec -> abs(dot(grid_basis_vec, k_dir)/(norm(grid_basis_vec) * norm(k_dir))) < 1e-2,
        get_grid_basis(momentum_grid)
    )

    if parallel_basis_index !== nothing
        plot_result = plot_bands_along_grid_slice(
            problem, parallel_basis_index;
            band_nums = band_nums,
            plot_kwargs = plot_kwargs
        )
        return plot_result
    end

    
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
    extrapolate::Bool = true,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, = problem.settings

    ik, = get_momentum_indices(momentum_grid)

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ik,))

    plt = plot(; legend=false)

    grid_k_points = momentum_grid.grid_k_points

    kx_idxs = Int[]
    ky_idxs = Int[]
    Es = Float64[]
    handled_grid_idxs = Set{Int}()

    leftmost_idx = 5 + 3 * momentum_grid.num_layers * (momentum_grid.num_layers - 1)
    stack = [(leftmost_idx, 1, 1 + momentum_grid.num_layers)]  # (grid_idx, kx_idx, ky_idx)

    while !isempty(stack)
        grid_idx, kx_idx, ky_idx = pop!(stack)

        if grid_idx in handled_grid_idxs
            continue
        end
        push!(handled_grid_idxs, grid_idx)

        push!(kx_idxs, kx_idx)
        push!(ky_idxs, ky_idx)

        energy_val = energies[
            ik => grid_idx,
            iband => band_num
        ]
        push!(Es, energy_val)

        neighbors = get_triangular_neighbor_indices(momentum_grid, grid_idx)

        # Rightwards interpolation
        if neighbors[1] != -1
            itp_vals = [
                energy_val,
                energies[
                    ik => neighbors[1],
                    iband => band_num
                ]
            ]

            if neighbors[2] != -1
                push!(itp_vals, energies[
                    ik => neighbors[2],
                    iband => band_num
                ])
            end
            if neighbors[6] != -1
                push!(itp_vals, energies[
                    ik => neighbors[6],
                    iband => band_num
                ])
            end

            push!(kx_idxs, kx_idx + 1)
            push!(ky_idxs, ky_idx)

            itp_energy_val = sum(itp_vals) / length(itp_vals)
            push!(Es, itp_energy_val)
        end

        # Push in reverse order of recursive calls
        if neighbors[6] != -1
            push!(stack, (neighbors[6], kx_idx + 1, ky_idx - 1))
        end

        if neighbors[2] != -1
            push!(stack, (neighbors[2], kx_idx + 1, ky_idx + 1))
        end

        if neighbors[1] != -1
            push!(stack, (neighbors[1], kx_idx + 2, ky_idx))
        end
    end

    kxs = [k[1] for k in grid_k_points]
    kys = [k[2] for k in grid_k_points]

    k_tol = momentum_grid.k_spacing / 100
    kx_grid = sort(unique(kx -> kx == 0 ? 0.0 : kx, round(kx / k_tol) * k_tol for kx in kxs))
    ky_grid = sort(unique(ky -> ky == 0 ? 0.0 : ky, round(ky / k_tol) * k_tol for ky in kys))

    E_grid = fill(NaN, length(ky_grid), length(kx_grid))

    for (kx_idx, ky_idx, E_val) in zip(kx_idxs, ky_idxs, Es)
        E_grid[ky_idx, kx_idx] = E_val
    end

    surface!(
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
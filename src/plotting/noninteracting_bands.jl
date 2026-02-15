using Plots, ITensors, Parameters, Printf, StaticArrays, ScatteredInterpolation
using ..BandHartreeFock: memoize_field!, RectangularGrid
# using .Utils: get_noninteracting_bands, get_noninteracting_spectrum_at_k, find_μ, n_F, get_momentum_gridpoints
using .Utils
using .Analysis
using .Analysis: BandSelection, compute_multiplet_indices

# Plot without interpolation when slice aligns with gridpoints
function plot_bands_along_slice_aligned(
    problem::HFProblem{D}, ik_slice::Vector{NTuple{D, Int64}};
    plot_kwargs::NamedTuple=NamedTuple(),
    horiz_axis_vals::AbstractVector = 1:length(ik_slice),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing
) where D
    energy_list = [get_noninteracting_spectrum_at_k(problem, ik_vals) for ik_vals in ik_slice]
    bands = transpose(reduce(hcat, energy_list))
        
    if band_nums === nothing
        filtered_bands = bands
    else
        filtered_bands = bands[:, band_nums]
    end

    bandplot = plot(
        horiz_axis_vals,
        filtered_bands;
        legends=false, c=:red, ylabel="Energy",
        title="Bands along slice", plot_kwargs...
    )
    return bandplot
end

# Plot along a grid-basis aligned slice
function plot_bands_along_grid_slice(
    problem::HFProblem{D}, grid_index::Int;
    fixed_index_vals::Union{NTuple{D, Int}, Nothing} = nothing,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where D
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    chosen_index = momentum_indices[grid_index]
    grid_basis = get_grid_basis(momentum_grid)
    basis_norms = [norm(μ) for μ in grid_basis]
    chosen_basis_norm = basis_norms[grid_index]
    chosen_slice_grid = [(ik_val - dim(chosen_index)/2 - 1) * chosen_basis_norm for ik_val in eachval(chosen_index)]

    # Default to halfway along each index (closest gridpoint to Γ point)
    if fixed_index_vals === nothing
        fixed_index_vals = Tuple(div(dim(curr_index), 2) for curr_index in momentum_indices)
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
        horiz_axis_vals=chosen_slice_grid
    )
        
    grid_dims = [dim(ikμ) for ikμ in momentum_indices]
    formatted_k_labels = [
        "kμ$i=$(@sprintf("%.2G", (ikμ_val - grid_μ_dim/2 - 1) * μ_norm))"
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

# TODO: fix
function plot_bands_along_kaxis(
    problem::HFProblem;
    plot_kwargs::NamedTuple=NamedTuple(),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing
)
    @unpack momentum_grid, = problem.settings

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)
    
    if iaxis == ikx
        k_slice = [(i, fixed_indices[iky], fixed_indices[ikz]) for i in eachval(ikx)]
        axis_kvals = [kx_grid[i] for i in eachval(ikx)]
        fixed_kvals = (("ky", ky_grid[fixed_indices[iky]]), ("kz", kz_grid[fixed_indices[ikz]]))
        horiz_label = "kx"
    elseif iaxis == iky
        k_slice = [(fixed_indices[ikx], i, fixed_indices[ikz]) for i in eachval(iky)]
        axis_kvals = [ky_grid[i] for i in eachval(iky)]
        fixed_kvals = (("kx", kx_grid[fixed_indices[ikx]]), ("kz", kz_grid[fixed_indices[ikz]]))
        horiz_label = "ky"
    else
        k_slice = [(fixed_indices[ikx], fixed_indices[iky], i) for i in eachval(ikz)]
        axis_kvals = [kz_grid[i] for i in eachval(ikz)]
        fixed_kvals = (("kx", kx_grid[fixed_indices[ikx]]), ("ky", ky_grid[fixed_indices[iky]]))
        horiz_label = "kz"
    end

    bandplot = plot_bands_along_slice(
        problem, k_slice;
        plot_kwargs=plot_kwargs,
        horiz_axis_vals=axis_kvals,
        band_nums=band_nums
    )

    formatted_kval_1 = @sprintf("%.2G", fixed_kvals[1][2])
    formatted_kval_2 = @sprintf("%.2G", fixed_kvals[2][2])

    if !haskey(plot_kwargs, :title)
        title!(bandplot, "Bands along $(fixed_kvals[1][1])=$formatted_kval_1, $(fixed_kvals[2][1])=$formatted_kval_2")
    end
    if !haskey(plot_kwargs, :xlabel)
        xlabel!(bandplot, "$horiz_label")
    end
    return bandplot
end

# TODO: fix
function plot_filled_states_plane(
    problem::HFProblem,  fixed_index::Pair{Index{Int64}, Int64}, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.1
)
    @unpack ikx, iky, ikz, iorbs = problem.settings

    states_per_k = prod(dim, values(iorbs))
    
    k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, problem.settings)
    
    energies, _ = get_noninteracting_bands(problem)

    num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * states_per_k
    μ = find_μ(energies, num_filled_states, T=T/10)
    iband = uniqueind(energies, (ikx, iky, ikz))
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))
    occupancies = [occupancy_tens[
        ikx => ikx_val,
        iky => iky_val,
        ikz => ikz_val
    ] for (ikx_val, iky_val, ikz_val) in k_values]

    horizontal_coords = getindex.(k_grid_points, 1)
    vertical_coords = getindex.(k_grid_points, 2)
    occ_plot = scatter(
        horizontal_coords, vertical_coords;
        alpha=occupancies, c=:blue, labels=false,
        title="Occupied states: $(fixed_kval[1])=$(fixed_kval[2]), band $band_num",
        xlabel=axis_titles[1],
        ylabel=axis_titles[2],
        plot_kwargs...
    )
    
    return occ_plot
end

# TODO: fix
function plot_μ_occupied_states_plane(
    problem::HFProblem, fixed_index::Pair{Index{Int64}, Int64}, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.1
)
    @unpack ikx, iky, ikz = problem.settings
    
    k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, problem.settings)
    
    energies, _ = get_noninteracting_bands(problem)
    
    iband = uniqueind(energies, (ikx, iky, ikz))
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))
    occupancies = [occupancy_tens[
        ikx => ikx_val,
        iky => iky_val,
        ikz => ikz_val
    ] for (ikx_val, iky_val, ikz_val) in k_values]

    horizontal_coords = getindex.(k_grid_points, 1)
    vertical_coords = getindex.(k_grid_points, 2)
    occ_plot = scatter(
        horizontal_coords, vertical_coords;
        alpha=occupancies, c=:blue, labels=false,
        title="Occupied states: $(fixed_kval[1])=$(fixed_kval[2]), band $band_num",
        xlabel=axis_titles[1],
        ylabel=axis_titles[2],
        plot_kwargs...
    )

    return occ_plot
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

    if momentum_grid isa RectangularGrid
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

# Special case when grid basis is orthogonal, skips interpolation
function plot_3d_band_structure_orthog(
    problem::HFProblem{D, MG};
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, MG <: RectangularGrid}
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

function plot_chern_heatmap(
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

function plot_simple_chern_heatmap(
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
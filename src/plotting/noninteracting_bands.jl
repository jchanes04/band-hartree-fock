using Plots, ITensors, Parameters, Printf
using ..BandHartreeFock: memoize_field!
# using .Utils: get_noninteracting_bands, get_noninteracting_spectrum_at_k, find_μ, n_F, get_momentum_gridpoints
using .Utils

# FIX LATER

function plot_bands_along_slice(
    problem::HFProblem, k_slice::Vector{Tuple{Int64, Int64, Int64}};
    bands_plot_kwargs::NamedTuple=NamedTuple(),
    horiz_axis_vals::AbstractVector = 1:length(k_slice),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing
)
    energy_list = [get_noninteracting_spectrum_at_k(problem, ikx_val, iky_val, ikz_val) for (ikx_val, iky_val, ikz_val) in k_slice]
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
        title="Bands along slice", bands_plot_kwargs...
    )
    return bandplot
end

function plot_bands_along_kaxis(
    problem::HFProblem, iaxis::Index{Int64}, fixed_indices::Dict{Index{Int64}, Int64};
    bands_plot_kwargs::NamedTuple=NamedTuple(),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing
)
    @unpack ikx, iky, ikz, momentum_grid = problem.settings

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
        bands_plot_kwargs=bands_plot_kwargs,
        horiz_axis_vals=axis_kvals,
        band_nums=band_nums
    )

    formatted_kval_1 = @sprintf("%.2G", fixed_kvals[1][2])
    formatted_kval_2 = @sprintf("%.2G", fixed_kvals[2][2])

    if !haskey(bands_plot_kwargs, :title)
        title!(bandplot, "Bands along $(fixed_kvals[1][1])=$formatted_kval_1, $(fixed_kvals[2][1])=$formatted_kval_2")
    end
    if !haskey(bands_plot_kwargs, :xlabel)
        xlabel!(bandplot, "$horiz_label")
    end
    return bandplot
end

function plot_filled_states_plane(
    problem::HFProblem,  fixed_index::Pair{Index{Int64}, Int64}, filling_frac::Float64;
    band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.1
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
        occ_plot_kwargs...
    )
    
    return occ_plot
end

function plot_μ_occupied_states_plane(
    problem::HFProblem, fixed_index::Pair{Index{Int64}, Int64}, μ::Real;
    band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.1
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
        occ_plot_kwargs...
    )

    return occ_plot
end

function plot_3d_band_structure(
    problem::HFProblem,
    axis1::Index{Int},
    axis2::Index{Int},
    fixed::Pair{Index{Int},Int};
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikz, momentum_grid = problem.settings
    fixed_axis, fixed_val = fixed

    @assert axis1 != axis2
    @assert fixed_axis ∉ (axis1, axis2)

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)

    grid(idx) = idx === ikx ? kx_grid :
                idx === iky ? ky_grid :
                              kz_grid

    label(idx) = idx === ikx ? "kx" :
                 idx === iky ? "ky" :
                               "kz"

    k1_grid = grid(axis1)
    k2_grid = grid(axis2)

    nk1 = dim(axis1)
    nk2 = dim(axis2)

    energies, _ = get_noninteracting_bands(problem)
    iband = uniqueind(energies, (ikx, iky, ikz))

    plt = plot(; legend=false)

    E = zeros(nk1, nk2)
    for (i1, k1) in enumerate(eachval(axis1)),
        (i2, k2) in enumerate(eachval(axis2))

        E[i1, i2] = energies[
            axis1 => k1,
            axis2 => k2,
            fixed_axis => fixed_val,
            iband => band_num
        ]
    end

    surface!(
        k1_grid,
        k2_grid,
        E;
        plot_kwargs...
    )

    fixed_kval = grid(fixed_axis)[fixed_val]
    formatted_kval = @sprintf("%.2G", fixed_kval)

    xlabel!(plt, label(axis1))
    ylabel!(plt, label(axis2))
    zlabel!(plt, "Energy")
    title!(plt, "$(label(fixed_axis)) = $formatted_kval, band $band_num")

    return plt
end

using Plots, ITensors
include("Utility.jl")
include("../scripts/problemDefs.jl")

function plot_bands_along_slice(
    H::ITensor, k_slice::Vector{Tuple{Int64, Int64, Int64}}, params::HamiltonianParams;
    bands_plot_kwargs::NamedTuple=NamedTuple()
)
    energy_list = [get_spectrum_at_k(H, ikx_val, iky_val, ikz_val, params) for (ikx_val, iky_val, ikz_val) in k_slice]
    bands = transpose(reduce(hcat, energy_list))
    bandplot = plot(bands; legends=false, c=:red, bands_plot_kwargs...)
    return bandplot
end

function plot_bands_along_kaxis(
    H::ITensor, iaxis::Index{Int64}, fixed_indices::Dict{Index{Int64}, Int64}, params::HamiltonianParams;
    bands_plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikx = params

    if iaxis == ikx
        k_slice = [(i, fixed_indices[iky], fixed_indices[ikz]) for i in 1:dim(ikx)]
    elseif iaxis == iky
        k_slice = [(fixed_indices[ikx], i, fixed_indices[ikz]) for i in 1:dim(iky)]
    else
        k_slice = [(fixed_indices[ikx], fixed_indices[iky], i) for i in 1:dim(ikz)]
    end

    bandplot = plot_bands_along_slice(H, k_slice, params; bands_plot_kwargs=bands_plot_kwargs)
    return bandplot
end

function plot_filled_states_plane(
    H::ITensor, fixed_index::Pair{Index{Int64}, Int64}, filling_frac::Float64, states_per_k::Int64, params::HamiltonianParams; band_num::Int64 = 1
)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = params
    fixed_axis, fixed_index_val = fixed_index

    T = 1
    
    if fixed_axis == ikx
        k_grid_points = [(ky_grid[i], kz_grid[j]) for i in 1:dim(iky), j in 1:dim(ikz)]
        k_values = [(fixed_index_val, i, j) for i in 1:dim(iky), j in 1:dim(ikz)]
    elseif fixed_axis == iky
        k_grid_points = [(kx_grid[i], kz_grid[j]) for i in 1:dim(ikx), j in 1:dim(ikz)]
        k_values = [(i, fixed_index_val, j) for i in 1:dim(ikx), j in 1:dim(ikz)]
    else
        k_grid_points = [(kx_grid[i], ky_grid[j]) for i in 1:dim(ikx), j in 1:dim(iky)]
        k_values = [(i, j, fixed_index_val) for i in 1:dim(ikx), j in 1:dim(iky)]
    end
    
    energy_list = [get_spectrum_at_k(H, ikx_val, iky_val, ikz_val, params) for (ikx_val, iky_val, ikz_val) in k_values]
    num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * states_per_k
    μ = find_μ(energy_list, num_filled_states, T=0.1)
    occupancies = [n_F(E_vals[band_num], μ, T) for E_vals in energy_list]

    horizontal_coords = getindex.(k_grid_points, 1)
    vertical_coords = getindex.(k_grid_points, 2)
    occ_plot = scatter(horizontal_coords, vertical_coords; alpha=occupancies, c=:blue, labels=false)

    return occ_plot
end

function plot_μ_occupied_states_plane(
    H::ITensor, fixed_index::Pair{Index{Int64}, Int64}, μ::Real, params::HamiltonianParams; band_num::Int64 = 1
)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = params
    fixed_axis, fixed_index_val = fixed_index

    T = 1
    
    if fixed_axis == ikx
        k_grid_points = [(ky_grid[i], kz_grid[j]) for i in 1:dim(iky), j in 1:dim(ikz)]
        k_values = [(fixed_index_val, i, j) for i in 1:dim(iky), j in 1:dim(ikz)]
    elseif fixed_axis == iky
        k_grid_points = [(kx_grid[i], kz_grid[j]) for i in 1:dim(ikx), j in 1:dim(ikz)]
        k_values = [(i, fixed_index_val, j) for i in 1:dim(ikx), j in 1:dim(ikz)]
    else
        k_grid_points = [(kx_grid[i], ky_grid[j]) for i in 1:dim(ikx), j in 1:dim(iky)]
        k_values = [(i, j, fixed_index_val) for i in 1:dim(ikx), j in 1:dim(iky)]
    end
    
    energy_list = [get_spectrum_at_k(H, ikx_val, iky_val, ikz_val, params) for (ikx_val, iky_val, ikz_val) in k_values]
    occupancies = [n_F(E_vals[band_num], μ, T) for E_vals in energy_list]

    horizontal_coords = getindex.(k_grid_points, 1)
    vertical_coords = getindex.(k_grid_points, 2)
    occ_plot = scatter(horizontal_coords, vertical_coords; alpha=occupancies, c=:blue, labels=false)

    return occ_plot
end
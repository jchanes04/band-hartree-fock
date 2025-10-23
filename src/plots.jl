using Plots, ITensors
include("Utility.jl")
include("../scripts/problemDefs.jl")

function plot_bands_along_slice(
    H::ITensor, k_slice::Vector{Tuple{Int64, Int64, Int64}}, params::HamiltonianParams;
    bands_plot_kwargs::NamedTuple=NamedTuple()
)
    energy_list = [get_spectrum_at_k(H, ikx_val, iky_val, ikz_val, params) for (ikx_val, iky_val, ikz_val) in k_slice]
    bands = transpose(reduce(hcat, energy_list))
    bandplot = plot(
        bands;
        legends=false, c=:red, ylabel="Energy",
        title="Bands along slice", bands_plot_kwargs...
    )
    return bandplot
end

function plot_bands_along_kaxis(
    H::ITensor, iaxis::Index{Int64}, fixed_indices::Dict{Index{Int64}, Int64}, params::HamiltonianParams;
    bands_plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikx, kx_grid, ky_grid, kz_grid = params

    if iaxis == ikx
        k_slice = [(i, fixed_indices[iky], fixed_indices[ikz]) for i in eachval(ikx)]
        fixed_kvals = (("ky", ky_grid[fixed_indices[iky]]), ("kz", kz_grid[fixed_indices[ikz]]))
        horiz_label = "kx"
    elseif iaxis == iky
        k_slice = [(fixed_indices[ikx], i, fixed_indices[ikz]) for i in eachval(iky)]
        fixed_kvals = (("kx", kx_grid[fixed_indices[ikx]]), ("kz", kz_grid[fixed_indices[ikz]]))
        horiz_label = "ky"
    else
        k_slice = [(fixed_indices[ikx], fixed_indices[iky], i) for i in eachval(ikz)]
        fixed_kvals = (("kx", kx_grid[fixed_indices[ikx]]), ("ky", ky_grid[fixed_indices[iky]]))
        horiz_label = "kz"
    end

    bandplot = plot_bands_along_slice(H, k_slice, params; bands_plot_kwargs=bands_plot_kwargs)

    if !haskey(bands_plot_kwargs, :title)
        title!(bandplot, "Bands along $(fixed_kvals[1][1])=$(fixed_kvals[1][2]), $(fixed_kvals[2][1])=$(fixed_kvals[2][2])")
    end
    if !haskey(bands_plot_kwargs, :xlabel)
        xlabel!(bandplot, "$(horiz_label)")
    end
    return bandplot
end

function plot_filled_states_plane(
    H::ITensor, fixed_index::Pair{Index{Int64}, Int64}, filling_frac::Float64, states_per_k::Int64, params::HamiltonianParams;
    band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = params

    T = 1
    
    k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, params)
    
    energies, _ = get_eigen_tensors(H, params)
    num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * states_per_k
    μ = find_μ(energies, num_filled_states, T=0.1)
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
    H::ITensor, fixed_index::Pair{Index{Int64}, Int64}, μ::Real, params::HamiltonianParams;
    band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = params

    T = 1
    
    k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, params)
    
    energies, _ = get_eigen_tensors(H, params)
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

function get_plane_scatterpoints(fixed_index::Pair{Index{Int64}, Int64}, params::HamiltonianParams)
    @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = params
    fixed_axis, fixed_index_val = fixed_index
    
    if fixed_axis == ikx
        k_grid_points = [(ky_grid[i], kz_grid[j]) for i in eachval(iky), j in eachval(ikz)]
        k_values = [(fixed_index_val, i, j) for i in eachval(iky), j in eachval(ikz)]
        fixed_kval = ("kx", kx_grid[fixed_index_val])
        axis_titles = ("ky", "kz")
    elseif fixed_axis == iky
        k_grid_points = [(kx_grid[i], kz_grid[j]) for i in eachval(ikx), j in eachval(ikz)]
        k_values = [(i, fixed_index_val, j) for i in eachval(ikx), j in eachval(ikz)]
        fixed_kval = ("ky", ky_grid[fixed_index_val])
        axis_titles = ("kx", "kz")
    else
        k_grid_points = [(kx_grid[i], ky_grid[j]) for i in eachval(ikx), j in eachval(iky)]
        k_values = [(i, j, fixed_index_val) for i in eachval(ikx), j in eachval(iky)]
        fixed_kval = ("kz", kz_grid[fixed_index_val])
        axis_titles = ("kx", "ky")
    end

    return (
        k_grid_points=k_grid_points,
        k_values=k_values,
        fixed_kval=fixed_kval,
        axis_titles=axis_titles
    )
end

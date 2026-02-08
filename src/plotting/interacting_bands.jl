using Plots, ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: memoize_field!, AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid
using .Utils: get_noninteracting_bands, get_noninteracting_spectrum_at_k, find_μ, n_F
using .HartreeFock: SolverSettings, get_interacting_bands

function plot_bands_along_slice(
    problem::HFProblem{D, MG, P, HT, MS}, solver_settings::SolverSettings, k_slice::Vector{Tuple{Int64, Int64, Int64}};
    bands_plot_kwargs::NamedTuple=NamedTuple()
) where {D, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_indices, = problem.settings
    ikμ1, ikμ2, ikμ3
    
    energies, _ = get_interacting_bands(problem, solver_settings)
    iband = uniqueind(energies, (ikμ1, ikμ2, ikμ3))

    energy_tensors = [
        energies * 
            onehot(ikμ1 => ikμ1_val) *
            onehot(ikμ2 => ikμ2_val) *
            onehot(ikμ3 => ikμ3_val)
        for (ikμ1_val, ikμ2_val, ikμ3_val) in k_slice
    ]
    energy_lists = [
        [
            tens[iband => iband_val]
            for iband_val in eachval(iband)
        ]
        for tens in energy_tensors
    ]

    bands = transpose(reduce(hcat, energy_lists))
    bandplot = plot(
        bands;
        legends=false, c=:red, ylabel="Energy",
        title="Bands along slice", bands_plot_kwargs...
    )
    return bandplot
end

function plot_bands_along_slice(
    problem::HFProblem{D, MG, P, HT, MS}, solver_settings::SolverSettings, k_slice::Vector{Tuple{Int64, Int64, Int64}};
    bands_plot_kwargs::NamedTuple=NamedTuple()
) where {D, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    throw(ErrorException("Folded plots not implemented yet"))
end

function plot_bands_along_kaxis(
    problem::HFProblem, solver_settings::SolverSettings, iaxis::Index{Int64}, fixed_indices::Dict{Index{Int64}, Int64};
    bands_plot_kwargs::NamedTuple=NamedTuple()
)
    # FIX LATER
    @unpack momentum_indices, momentum_grid = problem.settings

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)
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

    bandplot = plot_bands_along_slice(problem, solver_settings, k_slice; bands_plot_kwargs=bands_plot_kwargs)

    if !haskey(bands_plot_kwargs, :title)
        title!(bandplot, "Bands along $(fixed_kvals[1][1])=$(fixed_kvals[1][2]), $(fixed_kvals[2][1])=$(fixed_kvals[2][2])")
    end
    if !haskey(bands_plot_kwargs, :xlabel)
        xlabel!(bandplot, "$(horiz_label)")
    end
    return bandplot
end

function plot_filled_states_plane(
    problem::HFProblem, solver_settings::SolverSettings, fixed_index::Pair{Index{Int64}, Int64}, filling_frac::Float64;
    band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack ikx, iky, ikz, iorbs, momentum_grid = problem.settings

    states_per_k = prod(dim, values(iorbs))
    T = 1
    
    k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, problem.settings)
    
    energies, _ = get_interacting_bands(problem, solver_settings)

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

# TODO
# function plot_μ_occupied_states_plane(
#     problem::HFProblem, fixed_index::Pair{Index{Int64}, Int64}, μ::Real;
#     band_num::Int64 = 1, occ_plot_kwargs::NamedTuple=NamedTuple()
# )
#     @unpack ikx, iky, ikz, kx_grid, ky_grid, kz_grid = problem.settings

#     T = 1
    
#     k_grid_points, k_values, fixed_kval, axis_titles = get_plane_scatterpoints(fixed_index, problem.settings)
    
#     energies, _ = get_noninteracting_bands(problem)
    
#     iband = uniqueind(energies, (ikx, iky, ikz))
#     occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))
#     occupancies = [occupancy_tens[
#         ikx => ikx_val,
#         iky => iky_val,
#         ikz => ikz_val
#     ] for (ikx_val, iky_val, ikz_val) in k_values]

#     horizontal_coords = getindex.(k_grid_points, 1)
#     vertical_coords = getindex.(k_grid_points, 2)
#     occ_plot = scatter(
#         horizontal_coords, vertical_coords;
#         alpha=occupancies, c=:blue, labels=false,
#         title="Occupied states: $(fixed_kval[1])=$(fixed_kval[2]), band $band_num",
#         xlabel=axis_titles[1],
#         ylabel=axis_titles[2],
#         occ_plot_kwargs...
#     )

#     return occ_plot
# end

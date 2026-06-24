using Plots, ITensors, Parameters, Printf, StaticArrays, Contour
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid
using .Utils
using .Analysis
using .HartreeFock: SolverSettings, get_interacting_bands

function plot_filled_states_plane(
    problem::HFProblem, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("2D filled state plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    energies, _ = get_interacting_bands(problem, solver_settings)

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(energies, num_filled_states, T=T)
    iband = uniqueind(energies, momentum_indices)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    kxs = Float64[]
    kys = Float64[]
    occupancies = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ikx => ikx_val,
            iky => iky_val
        ]
        push!(occupancies, occ)
    end

    occ_plot = scatter(
        kxs, kys;
        alpha=occupancies, c=:blue, labels=false,
        title="Interacting Occupied states: band $band_num",
        plot_kwargs...
    )
    
    return occ_plot
end

function plot_μ_occupied_states_plane(
    problem::HFProblem, solver_settings::SolverSettings, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("2D filled state plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    energies, _ = get_interacting_bands(problem, solver_settings)

    iband = uniqueind(energies, momentum_indices)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    kxs = Float64[]
    kys = Float64[]
    occupancies = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ikx => ikx_val,
            iky => iky_val
        ]
        push!(occupancies, occ)
    end

    occ_plot = scatter(
        kxs, kys;
        alpha=occupancies, c=:blue, labels=false,
        title="Interacting Occupied states: band $band_num",
        plot_kwargs...
    )
    
    return occ_plot
end

function plot_filled_fermi_surface(
    problem::HFProblem, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("2D filled state plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    if !(momentum_grid isa ParallelogramGrid)
        throw(ErrorException("Fermi surface contour computation not implemented for non-parallelogram grids"))
    end

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    energies, _ = get_interacting_bands(problem, solver_settings)

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(energies, num_filled_states, T=T)
    iband = uniqueind(energies, momentum_indices)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    occupancies = Array{Float64}(undef, dim(ikx), dim(iky))
    kxs = Float64[]
    kys = Float64[]

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ikx => ikx_val,
            iky => iky_val
        ]
        occupancies[ikx_val, iky_val] = occ
    end

    unique_kxs = sort(unique(kxs))
    unique_kys = sort(unique(kys))

    cnt = Contour.contour(unique_kxs, unique_kys, occupancies, 0.5)
    fs_plot = plot()
    for line in lines(cnt)
        line_kxs, line_kys = coordinates(line)
        num_points = length(line_kxs)

        function x_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_kx = line_kxs[segment_num]
            end_kx = line_kxs[mod1(segment_num + 1, num_points)]

            return segment_param * end_kx + (1 - segment_param) * start_kx
        end
        function y_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_ky = line_kys[segment_num]
            end_ky = line_kys[mod1(segment_num + 1, num_points)]

            return segment_param * end_ky + (1 - segment_param) * start_ky
        end

        plot!(
            fs_plot, x_func, y_func, 0.0, 1.0;
            aspect_ratio=:equal,
            plot_kwargs...
        )
    end

    return fs_plot
end

function plot_μ_occupied_fermi_surface(
    problem::HFProblem, solver_settings::SolverSettings, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("2D filled state plotting is only implemented for 2D systems."))
    end
    ikx, iky = momentum_indices

    if !(momentum_grid isa ParallelogramGrid)
        throw(ErrorException("Fermi surface contour computation not implemented for non-parallelogram grids"))
    end

    energies, _ = get_interacting_bands(problem, solver_settings)

    iband = uniqueind(energies, momentum_indices)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    occupancies = Array{Float64}(undef, dim(ikx), dim(iky))
    kxs = Float64[]
    kys = Float64[]

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ikx => ikx_val,
            iky => iky_val
        ]
        occupancies[ikx_val, iky_val] = occ
    end

    unique_kxs = sort(unique(kxs))
    unique_kys = sort(unique(kys))

    cnt = Contour.contour(unique_kxs, unique_kys, occupancies, 0.5)
    fs_plot = plot()
    for line in lines(cnt)
        line_kxs, line_kys = coordinates(line)
        num_points = length(line_kxs)

        function x_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_kx = line_kxs[segment_num]
            end_kx = line_kxs[mod1(segment_num + 1, num_points)]

            return segment_param * end_kx + (1 - segment_param) * start_kx
        end
        function y_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_ky = line_kys[segment_num]
            end_ky = line_kys[mod1(segment_num + 1, num_points)]

            return segment_param * end_ky + (1 - segment_param) * start_ky
        end

        plot!(
            fs_plot, x_func, y_func, 0.0, 1.0;
            aspect_ratio=:equal,
            plot_kwargs...
        )
    end

    return fs_plot
end

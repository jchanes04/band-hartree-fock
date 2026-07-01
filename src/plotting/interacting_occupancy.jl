using Plots, ITensors, Parameters, Printf, StaticArrays, Contour
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid
using .Utils
using .Analysis
using .HartreeFock: SolverSettings, get_interacting_bands

function plot_filled_states_plane(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: ParallelogramGrid}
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

function plot_filled_states_plane(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = dim(ik)

    energies, _ = get_interacting_bands(problem, solver_settings)

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(energies, num_filled_states, T=T)
    iband = uniqueind(energies, ik)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    kxs = Float64[]
    kys = Float64[]
    occupancies = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ik_val, = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ik => ik_val
        ]
        push!(occupancies, occ)
    end

    occ_plot = scatter(
        kxs, kys;
        alpha=occupancies, c=:blue, labels=false,
        title="Occupied states: band $band_num",
        aspect_ratio=:equal,
        plot_kwargs...
    )
    
    return occ_plot
end

function plot_μ_occupied_states_plane(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: ParallelogramGrid}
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

function plot_μ_occupied_states_plane(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)

    energies, _ = get_interacting_bands(problem, solver_settings)

    iband = uniqueind(energies, ik)
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    kxs = Float64[]
    kys = Float64[]
    occupancies = Float64[]
    
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ik_val, = ik_vals
        kx, ky = k
        push!(kxs, kx)
        push!(kys, ky)

        occ = occupancy_tens[
            ik => ik_val
        ]
        push!(occupancies, occ)
    end

    occ_plot = scatter(
        kxs, kys;
        alpha=occupancies, c=:blue, labels=false,
        title="Occupied states: band $band_num",
        aspect_ratio=:equal,
        plot_kwargs...
    )
    
    return occ_plot
end

function plot_filled_fermi_surface(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: ParallelogramGrid}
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

function plot_filled_fermi_surface(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = dim(ik)

    energies, _ = get_interacting_bands(problem, solver_settings)

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(energies, num_filled_states, T=T)
    iband = uniqueind(energies, (ik,))
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    grid_k_points = momentum_grid.grid_k_points

    kx_idxs = Int[]
    ky_idxs = Int[]
    occupancies = Float64[]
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

        occ_val = occupancy_tens[
            ik => grid_idx
        ]
        push!(occupancies, occ_val)

        neighbors = get_triangular_neighbor_indices(momentum_grid, grid_idx)

        # Rightwards interpolation
        if neighbors[1] != -1
            itp_vals = [
                occ_val,
                occupancy_tens[
                    ik => neighbors[1]
                ]
            ]

            if neighbors[2] != -1
                push!(itp_vals, occupancy_tens[
                    ik => neighbors[2]
                ])
            end
            if neighbors[6] != -1
                push!(itp_vals, occupancy_tens[
                    ik => neighbors[6]
                ])
            end

            push!(kx_idxs, kx_idx + 1)
            push!(ky_idxs, ky_idx)

            itp_occ_val = sum(itp_vals) / length(itp_vals)
            push!(occupancies, itp_occ_val)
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

    occupancy_grid = fill(NaN, length(kx_grid), length(ky_grid))

    for (kx_idx, ky_idx, occ_val) in zip(kx_idxs, ky_idxs, occupancies)
        occupancy_grid[kx_idx, ky_idx] = occ_val
    end

    cnt = Contour.contour(kx_grid, ky_grid, occupancy_grid, 0.5)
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

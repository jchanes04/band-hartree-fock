using Plots, ITensors, Parameters, Printf, StaticArrays, Contour
using .Utils
using .Analysis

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
        title="Occupied states: band $band_num",
        aspect_ratio=:equal,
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
        title="Occupied states: band $band_num",
        aspect_ratio=:equal,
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
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: ParallelogramGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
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
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: TriangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = dim(ik)

    energies, _ = get_interacting_bands(problem, solver_settings)

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(energies, num_filled_states, T=T)
    iband = uniqueind(energies, (ik,))
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    points = Tuple{Float64, Float64}[]
    occ_vals = Float64[]

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ik_val, = ik_vals
        kx, ky = k

        push!(points, (kx, ky))

        push!(
            occ_vals,
            occupancy_tens[
                ik => ik_val,
            ]
        )
    end

    segments = ContourSegment[]

    for (i, j, k) in get_grid_triangles(momentum_grid)
        segment = triangle_contour_segment(
            points[i],
            points[j],
            points[k],
            occ_vals[i],
            occ_vals[j],
            occ_vals[k],
        )

        if segment !== nothing
            push!(segments, segment)
        end
    end

    contours = connect_contour_segments(segments)
    fs_plot = plot()

    for cont in contours
        num_points = length(cont)

        function x_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[1] + (1 - segment_param) * start_k[1]
        end
        function y_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[2] + (1 - segment_param) * start_k[2]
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
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, filling_frac::Float64;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, N_fold, MG <: TriangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)
    ikr, = get_folding_indices(problem)
    folding_tens = get_folding_tensor(problem)

    states_per_k = prod(dim, values(iorbs))
    num_gridpoints = dim(ik)

    energies, _ = get_interacting_bands(problem, solver_settings)

    # Need to get rid of states at unallowed (ikr, ifold) combinations
    folded_energies = energies * folding_tens

    num_filled_states = filling_frac * num_gridpoints * states_per_k
    μ = find_μ(folded_energies, num_filled_states, T=T)
    iband = uniqueind(folded_energies, (ik,))
    folded_occupancy_tens = map(x -> n_F(x, μ, T), folded_energies * onehot(iband => band_num))
    occupancy_tens = folded_occupancy_tens * folding_tens

    points = Tuple{Float64, Float64}[]
    occ_vals = Float64[]

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ik_val, = ik_vals
        kx, ky = k

        push!(points, (kx, ky))

        push!(
            occ_vals,
            occupancy_tens[
                ik => ik_val,
            ]
        )
    end

    segments = ContourSegment[]

    for (i, j, k) in get_grid_triangles(momentum_grid)
        segment = triangle_contour_segment(
            points[i],
            points[j],
            points[k],
            occ_vals[i],
            occ_vals[j],
            occ_vals[k],
        )

        if segment !== nothing
            push!(segments, segment)
        end
    end

    contours = connect_contour_segments(segments)
    fs_plot = plot()

    for cont in contours
        num_points = length(cont)

        function x_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[1] + (1 - segment_param) * start_k[1]
        end
        function y_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[2] + (1 - segment_param) * start_k[2]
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
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, μ::Real;
    band_num::Int64 = 1, plot_kwargs::NamedTuple=NamedTuple(), T::Number = 0.01
) where {D, N, MG <: TriangularGrid}
    @unpack momentum_grid, iorbs = problem.settings
    ik, = get_momentum_indices(momentum_grid)

    energies, _ = get_interacting_bands(problem, solver_settings)

    iband = uniqueind(energies, (ik,))
    occupancy_tens = map(x -> n_F(x, μ, T), energies * onehot(iband => band_num))

    points = Tuple{Float64, Float64}[]
    occ_vals = Float64[]

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ik_val, = ik_vals
        kx, ky = k

        push!(points, (kx, ky))

        push!(
            occ_vals,
            occupancy_tens[
                ik => ik_val,
            ]
        )
    end

    segments = ContourSegment[]

    for (i, j, k) in get_grid_triangles(momentum_grid)
        segment = triangle_contour_segment(
            points[i],
            points[j],
            points[k],
            occ_vals[i],
            occ_vals[j],
            occ_vals[k],
        )

        if segment !== nothing
            push!(segments, segment)
        end
    end

    contours = connect_contour_segments(segments)
    fs_plot = plot()

    for cont in contours
        num_points = length(cont)

        function x_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[1] + (1 - segment_param) * start_k[1]
        end
        function y_func(t)
            segment_num = mod1(floor(Int, t * num_points) + 1, num_points)
            segment_param = (t * num_points) % 1

            start_k = cont[segment_num]
            end_k = cont[mod1(segment_num + 1, num_points)]

            return segment_param * end_k[2] + (1 - segment_param) * start_k[2]
        end

        plot!(
            fs_plot, x_func, y_func, 0.0, 1.0;
            aspect_ratio=:equal,
            plot_kwargs...
        )
    end

    return fs_plot
end

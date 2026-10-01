using Plots, ITensors, Parameters, NaturalNeighbours
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid
using .Utils
using .HartreeFock: SolverSettings, get_interacting_bands
using .Analysis
using .Analysis: BandSelection, compute_multiplet_indices

# Plot without interpolation when slice aligns with gridpoints
function plot_bands_along_slice_aligned(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, ik_slice::Vector{NTuple{N, Int}};
    plot_kwargs::NamedTuple=NamedTuple(),
    horiz_axis_vals::AbstractVector = 1:length(ik_slice),
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    band_color_operator::Union{ITensor, Nothing} = nothing
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    iorbs_p = map(prime, iorbs)
    
    energies, wv = get_interacting_bands(problem, solver_settings)
    iband = uniqueind(energies, momentum_indices)

    energy_tensors = [
        energies * onehots(momentum_indices, ik_vals)
        for ik_vals in ik_slice
    ]
    energy_lists = [
        [
            tens[iband => iband_val]
            for iband_val in eachval(iband)
        ]
        for tens in energy_tensors
    ]

    if band_color_operator !== nothing
        if length(commoninds(band_color_operator, (iorbs..., iorbs_p...))) != 2*length(iorbs)
            throw(ErrorException("Band color operator is missing indices"))
        end

        if length(inds(band_color_operator)) > 2*length(iorbs)
            throw(ErrorException("Band color operator has too many indices"))
        end

        pointwise_wvs = [
            wv * onehots(momentum_indices, ik_vals)
            for ik_vals in ik_slice
        ]
        orb_wvs = [
            [
                tens * onehot(iband => iband_val)
                for iband_val in eachval(iband)
            ]
            for tens in pointwise_wvs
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

    bands = transpose(reduce(hcat, energy_lists))
    if band_nums === nothing
        filtered_bands = bands
    else
        filtered_bands = bands[:, band_nums]
    end

    bandplot = plot(
        horiz_axis_vals,
        filtered_bands;
        legends=false, c=:red, ylabel="Energy",
        title="Bands along slice", line_z = line_z,
        plot_kwargs...
    )
    return bandplot
end

function plot_bands_along_slice_aligned(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, ik_slice::Vector{NTuple{D, Int64}};
    bands_plot_kwargs::NamedTuple=NamedTuple(),
    horiz_axis_vals::AbstractVector = 1:length(ik_slice)
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    throw(ErrorException("Folded plots not implemented yet"))
end

# Plot along a grid-basis aligned slice
function plot_bands_along_grid_slice(
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings, grid_index::Int;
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
        fixed_index_vals = Tuple(div(dim(curr_index)+1, 2) for curr_index in momentum_indices)
    end
    ik_slice = [
        ntuple(
            j -> j == grid_index ? i : fixed_index_vals[j],
            length(momentum_indices)
        )
        for i in eachval(chosen_index)
    ]

    plot_result = plot_bands_along_slice_aligned(
        problem, solver_settings, ik_slice;
        plot_kwargs=plot_kwargs,
        band_nums=band_nums,
        band_color_operator=band_color_operator,
        horiz_axis_vals=chosen_slice_grid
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
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    plot_kwargs::NamedTuple=NamedTuple()
) where {
    D, N,
    MG <: TriangularGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    return plot_bands_along_grid_slice_unfolded(
        problem, solver_settings, axis;
        band_nums = band_nums,
        plot_kwargs = plot_kwargs
    )
end

function plot_bands_along_grid_slice_unfolded(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, axis::TriangularAxis;
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N, N_fold,
    MG <: TriangularGrid,
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    interacting_bands = get_interacting_bands(
        problem,
        solver_settings
    )

    energies = interacting_bands[1]
    wavefunctions = interacting_bands[2]

    folding_map, _ = get_folding_maps(problem)
    folding_indices = get_folding_indices(problem)

    grid_slice = get_grid_slice(momentum_grid, axis)

    if length(grid_slice) < 2
        throw(ErrorException(
            "Grid slice contains fewer than two momentum points."
        ))
    end

    k_first = first(grid_slice)[3]
    k_last = last(grid_slice)[3]

    slice_direction = normalize(k_last - k_first)

    horiz_axis_vals = [
        dot(k, slice_direction)
        for (_, _, k) in grid_slice
    ]

    max_num_bands = maximum(length, energies)

    if band_nums === nothing
        band_nums = collect(1:max_num_bands)
    elseif any(b -> !(1 <= b <= max_num_bands), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $max_num_bands."
        ))
    end

    orb_inds = Tuple(values(iorbs))

    plt = plot()

    for band_num in band_nums
        E_slice = fill(NaN, length(grid_slice))
        weight_slice = fill(NaN, length(grid_slice))

        for (i, (_, ik_vals, _)) in enumerate(grid_slice)
            #
            # Map this exact FBZ gridpoint to its folded RBZ block and
            # local folding component.
            #
            block, ifold_val = folding_map[ik_vals]

            if band_num > length(energies[block])
                continue
            end

            E_slice[i] = real(
                energies[block][band_num]
            )

            ifold = folding_indices[block]

            #
            # Infer the block-local band index from the interacting
            # wavefunction tensor.
            #
            iband = uniqueind(
                wavefunctions[block],
                (ifold, orb_inds...)
            )

            #
            # Select the interacting eigenstate and then its component
            # belonging to this particular FBZ momentum.
            #
            ψ_component =
                wavefunctions[block] *
                onehot(iband => band_num) *
                onehot(ifold => ifold_val)

            weight_slice[i] = clamp(
                real(norm(ψ_component)^2),
                0.0,
                1.0
            )
        end

        valid_points = findall(
            i ->
                isfinite(E_slice[i]) &&
                isfinite(weight_slice[i]),
            eachindex(E_slice)
        )

        isempty(valid_points) && continue

        series_kwargs = merge(
            (
                label = "Band $band_num",
                markerstrokewidth = 0,
            ),
            plot_kwargs
        )

        scatter!(
            plt,
            horiz_axis_vals[valid_points],
            E_slice[valid_points];
            markeralpha = weight_slice[valid_points],
            series_kwargs...
        )
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(plt, "Unfolded bands along $axis")
    end

    return plt
end

function plot_bands_along_direction(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings, direction;
    offset::Real = 0.0,
    band_nums::Union{AbstractVector{Int}, Nothing} = nothing,
    interpolation_resolution::Int = 200,
    plot_kwargs::NamedTuple = NamedTuple()
) where {
    D, N,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    if D != 2
        throw(ErrorException(
            "`plot_bands_along_direction` is only implemented for 2D systems."
        ))
    end

    @unpack momentum_grid = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_gridpoints = get_momentum_gridpoints(momentum_grid)

    k_points = [k for (_, k) in momentum_gridpoints]

    (
        direction_hat,
        hull_polygon,
        s_grid,
        slice_k_points
    ) = _direction_slice_geometry(
        k_points,
        direction,
        offset,
        interpolation_resolution
    )

    energies, _ = get_interacting_bands(problem, solver_settings)

    iband = uniqueind(energies, momentum_indices)

    if band_nums === nothing
        band_nums = collect(eachval(iband))
    elseif any(b -> !(1 <= b <= dim(iband)), band_nums)
        throw(ArgumentError(
            "Requested bands must lie between 1 and $(dim(iband))."
        ))
    end

    kxs = [k[1] for k in k_points]
    kys = [k[2] for k in k_points]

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

        itp = NaturalNeighbours.interpolate(
            kxs,
            kys,
            E_vals
        )

        E_slice = [
            k ∈ hull_polygon ?
                itp(k[1], k[2]) :
                NaN
            for k in slice_k_points
        ]

        series_kwargs = merge(
            (label = "Band $band_num",),
            plot_kwargs
        )

        plot!(
            plt,
            s_grid,
            E_slice;
            series_kwargs...
        )
    end

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k∥")
    end

    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "Energy")
    end

    if !haskey(plot_kwargs, :title)
        title!(
            plt,
            "Bands along direction " *
            @sprintf(
                "(%.3G, %.3G), offset = %.3G",
                direction_hat[1],
                direction_hat[2],
                offset
            )
        )
    end

    return plt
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

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    band_num::Int64 = 1,
    extrapolate::Bool = true,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: MomentumGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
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
            return plot_3d_band_structure_orthog(problem, solver_settings; band_num=band_num, plot_kwargs=plot_kwargs)
        end
    end

    energies, _ = get_interacting_bands(problem, solver_settings)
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
        plt,
        kx_grid,
        ky_grid,
        E_interps;
        plot_kwargs...
    )

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k1")
    end
    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "k2")
    end
    if !haskey(plot_kwargs, :zlabel)
        zlabel!(plt, "Energy")
    end
    if !haskey(plot_kwargs, :title)
        title!(plt, "Band $band_num")
    end

    return plt
end

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, MG <: TriangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, = problem.settings

    ik, = get_momentum_indices(momentum_grid)

    energies, _ = get_interacting_bands(problem, solver_settings)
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

function plot_3d_band_structure(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    folded = false,
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, N_fold, MG <: TriangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    if folded
        return plot_3d_band_structure_folded(
            problem, solver_settings;
            band_num = band_num,
            plot_kwargs = plot_kwargs
        )
    else
        throw(ErrorException("Unfolded plotting not implemented yet"))
    end
end

function plot_3d_band_structure_folded(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings;
    band_num::Int64 = 1,
    plot_kwargs::NamedTuple=NamedTuple()
) where {D, N, N_fold, MG <: TriangularGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    @unpack momentum_grid, = problem.settings

    ikr, _ = get_folding_indices(problem)

    energies, _ = get_interacting_bands(problem, solver_settings)
    iband = uniqueind(energies, (ikr,))

    plt = plot(; legend=false)

    _, reduced_k_points = get_RBZ(problem)

    kxs = Int[]
    kys = Int[]
    Es = Float64[]
    
    for (ikr_val, kr) in enumerate(reduced_k_points)
        kr_x, kr_y = kr
        push!(kxs, kr_x)
        push!(kys, kr_y)

        energy_val = energies[ikr => ikr_val, iband => band_num]
        push!(Es, energy_val)
    end

    itp = NaturalNeighbours.interpolate(kxs, kys, Es)
    hull_vertices = convex_hull(reduced_k_points)
    hull_polygon = VPolygon(hull_vertices)

    min_kx = min([kr[1] for kr in reduced_k_points])
    max_kx = max([kr[1] for kr in reduced_k_points])
    kx_grid = LinRange(min_kx, max_kx, 100)
    min_ky = min([kr[2] for kr in reduced_k_points])
    max_ky = max([kr[2] for kr in reduced_k_points])
    ky_grid = LinRange(min_ky, max_ky, 100)

    itp_xs = vec([kx for kx in kx_grid, _ in ky_grid])
    itp_ys = vec([ky for _ in kx_grid, ky in ky_grid])
    itp_ks = vec([(kx, ky) for kx in kx_grid, ky in ky_grid])

    itp_vals = itp(itp_xs, itp_ys; parallel=true)

    E_list = [
        k ∈ hull_polygon ? val : NaN
        for (k, val) in zip(itp_ks, itp_vals)
    ]

    E_grid = reshape(E_list, length(kx_grid), length(ky_grid))'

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
    problem::HFProblem{D, N, MG}, solver_settings::SolverSettings;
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

    energies, _ = get_interacting_bands(problem, solver_settings)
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

    if !haskey(plot_kwargs, :xlabel)
        xlabel!(plt, "k1")
    end
    if !haskey(plot_kwargs, :ylabel)
        ylabel!(plt, "k2")
    end
    if !haskey(plot_kwargs, :zlabel)
        zlabel!(plt, "Energy")
    end
    if !haskey(plot_kwargs, :title)
        title!(plt, "Band $band_num")
    end

    return plt
end

function plot_simple_berry_curvature(
    problem::HFProblem, solver_settings::SolverSettings;
    band_selection::BandSelection = FixedBandSelection([1]),
    plot_kwargs::NamedTuple=NamedTuple()
)
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    if length(momentum_indices) != 2
        throw(ErrorException("Berry curvature plotting is only implemented for 2D systems."))
    end

    _, field_matrix = compute_chern_number(problem, solver_settings, band_selection)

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


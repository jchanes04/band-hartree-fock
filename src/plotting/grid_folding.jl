using Parameters, Plots

function plot_folding_sectors(problem::HFProblem{D, N, MG, P, HT, MS};
    plot_kwargs::NamedTuple = NamedTuple()) where{
    D, N, N_fold,
    MG <: MomentumGrid,
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    _check_2d(problem)
    @unpack momentum_grid, = problem.settings

    folding_map, _ = get_folding_maps(problem)
    RBZ_fold_to_m, _ = get_fold_offset_maps(problem)

    # Type of a Q-lattice offset vector.
    MType = NTuple{N_fold, Int}

    BZ_groups = Dict{MType, Vector{SVector{D, Float64}}}()

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikr, fold_val = folding_map[ik_vals]
        m_vals = RBZ_fold_to_m[ikr][fold_val]
        push!(
            get!(BZ_groups, m_vals, SVector{D, Float64}[]),
            k
        )
    end

    plt = plot(; merge((aspect_ratio = :equal, xlabel = "kₓ", ylabel = "kᵧ",
        title = "Folding sectors"), plot_kwargs)...)

    for m_vals in sort(collect(keys(BZ_groups)))
        points = BZ_groups[m_vals]
        scatter!(
            plt,
            first.(points), last.(points);
            merge((label = "$m_vals",), plot_kwargs)...
        )
    end

    return plt
end

function plot_folding_sectors(problem::HFProblem{D, N, MG, P, HT, MS};
    plot_kwargs::NamedTuple = NamedTuple()) where {
    D, N, MG, P, HT, MS <: UniformMomentum
}
    _check_2d(problem)
    points = last.(collect(get_momentum_gridpoints(problem.settings.momentum_grid)))
    return scatter(first.(points), last.(points); merge((label = "Uniform momentum",
        aspect_ratio = :equal, xlabel = "kₓ", ylabel = "kᵧ", title = "Folding sectors"), plot_kwargs)...)
end

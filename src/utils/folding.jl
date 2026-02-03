using Parameters, Statistics
using ..BandHartreeFock

function wrap_to_BZ(settings::ProblemSettings, k::NTuple{3, Float64})
    @unpack reciprocal_basis, = settings

    G_mat = hcat(map(collect, reciprocal_basis)...)

    coeffs = G_mat \ collect(k)
    coeffs_wrapped = coeffs .- round.(coeffs)
    return Tuple(G_mat * coeffs_wrapped)
end

function compute_RBZ_unfolding(problem::HFProblem{P, HT, MS}) where {P <: AbstractPotential, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack ikx, iky, ikz, momentum_grid, = problem.settings

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)
    RBZ_points = [Iterators.product(kx_grid, ky_grid, kz_grid)...]

    folding_map = Dict([
        (ikx_val, iky_val, ikz_val) => (i, 1)
        for (i, (ikx_val, iky_val, ikz_val)) in enumerate(Iterators.product(eachval(ikx), eachval(iky), eachval(ikz)))
    ]...)
    unfolding_map = Dict([
        v => k
        for (k, v) in folding_map
    ]...)

    folding_index = Index(1, "pseudoband")
    k_index = Index(length(RBZ_points), "k_reduced")

    combiner_tens = sum(
        onehots((ikx, iky, ikz, k_index, folding_index), (ikx_val, iky_val, ikz_val, ik_val, ipb_val))
        for ((ikx_val, iky_val, ikz_val), (ik_val, ipb_val)) in folding_map
    )

    # Only folding index corresponds to {m_i} = {0}, so trivially always satisfies
    # momentum conservation necessary condition alpha_1 + alpha_2 = alpha_3 + alpha_4
    momentum_conservation_tens = onehots(
        (folding_index, folding_index', folding_index'', folding_index'''),
        (1, 1, 1, 1)
    )

    return MomentumFolding(
        folding_map=folding_map,
        unfolding_map=unfolding_map,
        RBZ_points=RBZ_points,
        folding_index=folding_index,
        k_index=k_index,
        combiner_tens=combiner_tens,
        momentum_conservation_tens=momentum_conservation_tens
    )
end

function compute_RBZ_unfolding(problem::HFProblem{P, HT, MS}) where {P <: AbstractPotential, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack momentum_structure, = problem
    @unpack ikx, iky, ikz, momentum_grid, = problem.settings

    println("Starting folding...")

    kx_grid, ky_grid, kz_grid = get_momentum_gridpoints(momentum_grid)

    Q_vectors = momentum_structure.Qs
    truncation_limit = momentum_structure.truncation_limit

    # Keep the given set of points, do not add any extra.
    # Determine which FBZ points are equivalent in the RBZ, and assign each Q difference
    # a pseudoband index. Each RBZ point will be sparsely related to a few other points from the FBZ
    # depending on where the (k_red + sum m_i Q_i) align with an existing FBZ gridpoint.

    RBZ_points = []
    RBZ_coupling_counts = []

    # TODO: at a later date, sacrifice debugging ability for more compact tensors
    # by changing from global to local Q <-> folding index maps
    max_pseudoband_index = 1
    m_pseudoband_map = Dict(Tuple([0 for _ in Q_vectors]) => 1)
    pseudoband_m_map = Dict(1 => Tuple([0 for _ in Q_vectors]))

    folding_map = Dict{NTuple{3, Int}, Tuple{Int, Int}}()
    unfolding_map = Dict{Tuple{Int, Int}, NTuple{3, Int}}()

    m_combs = [Iterators.product([-truncation_limit:truncation_limit for _ in Q_vectors]...)...]
    for (ikx_val, kx) in enumerate(kx_grid),
        (iky_val, ky) in enumerate(ky_grid),
        (ikz_val, kz) in enumerate(kz_grid)
        # Compute orbit modulo folding, check if new RBZ point,
        # if new then add to RBZ.
        # Then add to folding maps with correct RBZ index and pseudoband.

        orbit = Array{NTuple{3, Float64}}(undef, (2*truncation_limit + 1)^length(Q_vectors))
        for (i, m_vals) in enumerate(m_combs)
            Q_terms = [m .* Q for (m, Q) in zip(m_vals, Q_vectors)]
            k_point = (kx, ky, kz) .+ reduce(.+, Q_terms)
            
            orbit[i] = wrap_to_BZ(problem.settings, k_point)
        end

        matching_RBZ_idx = findfirst(rk -> any(k -> all(isapprox.(rk, k)), orbit), RBZ_points)

        if matching_RBZ_idx === nothing
            orbit_norms = map(k -> norm(k), orbit)
            _, min_norm_idx = findmin(orbit_norms)

            m_vals = m_combs[min_norm_idx]

            min_norm_k = orbit[min_norm_idx]
            push!(RBZ_points, min_norm_k)
            push!(RBZ_coupling_counts, 1)
            matching_RBZ_idx = length(RBZ_points)
        else
            m_comb_idx = findfirst(k -> all(isapprox.(RBZ_points[matching_RBZ_idx], k)), orbit)
            if m_comb_idx === nothing
                throw(ErrorException("Inconsistent equivalence during folding"))
            end

            m_vals = m_combs[m_comb_idx]

            RBZ_coupling_counts[matching_RBZ_idx] += 1
        end

        pseudoband_idx = get(m_pseudoband_map, m_vals, nothing)

        if pseudoband_idx === nothing
            max_pseudoband_index += 1
            m_pseudoband_map[m_vals] = max_pseudoband_index
            pseudoband_m_map[max_pseudoband_index] = m_vals
            pseudoband_idx = max_pseudoband_index
        end

        folding_map[(ikx_val, iky_val, ikz_val)] = (matching_RBZ_idx, pseudoband_idx)
        unfolding_map[(matching_RBZ_idx, pseudoband_idx)] = (ikx_val, iky_val, ikz_val)
    end

    folding_index = Index(length(m_pseudoband_map), "pseudoband")
    k_index = Index(length(RBZ_points), "k_reduced")

    combiner_tens = sum(
        onehots((ikx, iky, ikz, k_index, folding_index), (ikx_val, iky_val, ikz_val, ik_val, ipb_val))
        for ((ikx_val, iky_val, ikz_val), (ik_val, ipb_val)) in folding_map
    )

    momentum_conservation_tens = ITensor(folding_index, folding_index', folding_index'', folding_index''')

    for alpha_1 in eachval(folding_index),
        alpha_2 in eachval(folding_index),
        alpha_3 in eachval(folding_index)
        m_vals_1 = pseudoband_m_map[alpha_1]
        m_vals_2 = pseudoband_m_map[alpha_2]
        m_vals_3 = pseudoband_m_map[alpha_3]

        m_vals_4 = m_vals_1 .+ m_vals_2 .- m_vals_3

        # Get the pseudoband index of the lattice point that satisfies momentum conservation
        # If not found, it lies outside of the truncation limit or has no associated gridpoints
        alpha_4 = get(m_pseudoband_map, m_vals_4, nothing)

        if alpha_4 !== nothing
            momentum_conservation_tens += onehots(
                (folding_index, folding_index', folding_index'', folding_index'''),
                (alpha_1, alpha_2, alpha_3, alpha_4)
            )
        end
    end

    # Compute warning diagnostics
    uncoupled_frac = count(x -> x == 1, RBZ_coupling_counts) / length(RBZ_coupling_counts)
    if uncoupled_frac > 0.5
        println("WARNING: A high fraction ($uncoupled_frac) of points in the reduced Brillouin zone have only one corresponding first Brillouin zone point. Symmetry-breaking pseudobands may be weakly or entirely uncoupled, leading to slow convergence or not finding a symmetry-breaking minimum.")
    end

    mean_coupling = mean(RBZ_coupling_counts)
    if mean_coupling < 2
        println("WARNING: The average number of first Brillouin zone points for each reduced Brillouin zone point is low ($mean_coupling). Symmetry-breaking pseudobands may be weakly or entirely uncoupled, leading to slow convergence or not finding a symmetry-breaking minimum.")
    end

    println("Folding done!")

    @show folding_map
    @show m_pseudoband_map

    return MomentumFolding(
        folding_map=folding_map,
        unfolding_map=unfolding_map,
        RBZ_points=RBZ_points,
        folding_index=folding_index,
        k_index=k_index,
        combiner_tens=combiner_tens,
        momentum_conservation_tens=momentum_conservation_tens
    )
end

function get_RBZ(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.k_index, momentum_folding.RBZ_points
end

function get_folding_tensor(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.combiner_tens
end

function get_folding_maps(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.folding_map, momentum_folding.unfolding_map
end

function get_folding_indices(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.k_index, momentum_folding.folding_index
end

function get_momentum_conservation_tens(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.momentum_conservation_tens
end

function unfold_HF_tensor(problem::HFProblem, tens::ITensor)
    @unpack ikx, iky, ikz, iorbs = problem.settings
    folding_tens = get_folding_tensor(problem)
    ikr, ifold = get_folding_indices(problem)

    ikr_p = prime(ikr)
    ikr_pp = prime(ikr_p)
    ifold_p = prime(ifold)
    
    folding_tens_p = prime(folding_tens)

    tens_relabled = replaceind(tens, ikr, ikr_pp)

    diagonalize_kr_tens = ITensor(ikr, ikr_p, ikr_pp)
    for ikr_val in eachval(ikr)
        diagonalize_kr_tens += onehots((ikr, ikr_p, ikr_pp), (ikr_val, ikr_val, ikr_val))
    end

    split_kr_tens = tens_relabled * diagonalize_kr_tens

    return split_kr_tens * folding_tens * folding_tens_p
end
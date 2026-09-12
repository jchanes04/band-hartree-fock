using Parameters, Statistics, StaticArrays
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, MomentumGrid, LatticeBZ, MomentumDomain

function wrap_to_BZ(k::SVector{D, Float64}, momentum_domain::LatticeBZ{D}) where D
    reciprocal_basis = momentum_domain.reciprocal_basis

    G_mat = hcat(map(collect, reciprocal_basis)...)

    coeffs = G_mat \ collect(k)
    coeffs_wrapped = coeffs .- round.(coeffs)
    return SVector((G_mat * coeffs_wrapped)...)
end

function compute_RBZ_unfolding(problem::HFProblem{D, N, MG, P, HT, MS}) where
    {D, N, MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)
    index_points, k_points = zip(get_momentum_gridpoints(momentum_grid)...)

    folding_map = Dict([
        p => (i, 1)
        for (i, p) in enumerate(index_points)
    ]...)
    unfolding_map = Dict([
        v => k
        for (k, v) in folding_map
    ]...)

    folding_index = Index(1, "pseudoband")
    k_index = Index(length(k_points), "k_reduced")

    combiner_tens = sum(
        onehots((momentum_indices..., k_index, folding_index), (p..., ikr_val, ipb_val))
        for (p, (ikr_val, ipb_val)) in folding_map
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
        RBZ_points=collect(k_points),
        folding_index=folding_index,
        k_index=k_index,
        combiner_tens=combiner_tens,
        momentum_conservation_tens=momentum_conservation_tens
    )
end

function compute_RBZ_unfolding(problem::HFProblem{D, N, MG, P, HT, MS}) where
    {D, N, N_fold, MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    @unpack momentum_structure, = problem
    @unpack momentum_grid, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    Q_vectors = momentum_structure.Qs
    truncation_limit = momentum_structure.truncation_limit

    # Keep the given set of points, do not add any extra.
    # Determine which FBZ points are equivalent in the RBZ, and assign each Q difference
    # a pseudoband index. Each RBZ point will be sparsely related to a few other points from the FBZ
    # depending on where the (k_red + sum m_i Q_i) align with an existing FBZ gridpoint.

    RBZ_points = SVector{D, Float64}[]
    RBZ_coupling_counts = []

    # TODO: at a later date, sacrifice debugging ability for more compact tensors
    # by changing from global to local Q <-> folding index maps
    max_pseudoband_index = 1
    m_pseudoband_map = Dict(Tuple([0 for _ in Q_vectors]) => 1)
    pseudoband_m_map = Dict(1 => Tuple([0 for _ in Q_vectors]))

    folding_map = Dict{NTuple{N, Int}, Tuple{Int, Int}}()
    unfolding_map = Dict{Tuple{Int, Int}, NTuple{N, Int}}()

    # Identify unique Q lattice points within truncation limit
    # and track how to map all other Q lattice points to these canonical ones
    m_combs, canonical_mappings = generate_minimal_Q_lattice(momentum_grid.domain, Q_vectors, truncation_limit)

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        # Compute orbit modulo folding, check if new RBZ point,
        # if new then add to RBZ.
        # Then add to folding maps with correct RBZ index and pseudoband.

        orbit = Vector{SVector{D, Float64}}(undef, length(m_combs))
        for (i, m_vals) in enumerate(m_combs)
            Q_terms = [m .* Q for (m, Q) in zip(m_vals, Q_vectors)]
            k_point = k .+ reduce(.+, Q_terms)
            
            orbit[i] = wrap_to_BZ(k_point, momentum_grid.domain)
        end

        # See if the orbit overlaps existing RBZ point
        matching_RBZ_idx = findfirst(rk -> any(ok -> all(isapprox.(rk, ok)), orbit), RBZ_points)

        if matching_RBZ_idx === nothing
            # If new, choose minimum norm orbit point
            # as the representative
            orbit_norms = map(ok -> norm(ok), orbit)
            _, min_norm_idx = findmin(orbit_norms)

            m_vals = m_combs[min_norm_idx]

            min_norm_k = orbit[min_norm_idx]
            push!(RBZ_points, min_norm_k)
            push!(RBZ_coupling_counts, 1)
            matching_RBZ_idx = length(RBZ_points)
        else
            # If there is an existing match, find which point in the orbit matched
            m_comb_idx = findfirst(ok -> all(isapprox.(RBZ_points[matching_RBZ_idx], ok)), orbit)
            if m_comb_idx === nothing
                throw(ErrorException("Inconsistent equivalence during folding"))
            end

            m_vals = m_combs[m_comb_idx]

            RBZ_coupling_counts[matching_RBZ_idx] += 1
        end

        pseudoband_idx = get(m_pseudoband_map, m_vals, nothing)

        if pseudoband_idx === nothing
            # If no points have been folded with this m combination
            # create a new pseudoband index corresponding to it
            max_pseudoband_index += 1
            m_pseudoband_map[m_vals] = max_pseudoband_index
            pseudoband_m_map[max_pseudoband_index] = m_vals
            pseudoband_idx = max_pseudoband_index
        end

        folding_map[ik_vals] = (matching_RBZ_idx, pseudoband_idx)
        unfolding_map[(matching_RBZ_idx, pseudoband_idx)] = ik_vals
    end

    folding_index = Index(length(m_pseudoband_map), "pseudoband")
    k_index = Index(length(RBZ_points), "k_reduced")

    combiner_tens = sum(
        onehots((momentum_indices..., k_index, folding_index), (p..., ik_val, ipb_val))
        for (p, (ik_val, ipb_val)) in folding_map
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
        canonical_m_vals_4 = get(canonical_mappings, m_vals_4, nothing)
        alpha_4 = canonical_m_vals_4 === nothing ?
            nothing :
            get(m_pseudoband_map, canonical_m_vals_4, nothing)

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

# Identify set of unique Q lattice points modulo BZ
function generate_minimal_Q_lattice(
    momentum_domain::MomentumDomain,
    Q_vectors::Tuple{Vararg{SVector{D, Float64}}},
    truncation_limit::Int;
    tol::Float64 = 1e-6
) where D

    # Store representatives as a vector:
    # (wrapped_k, unwrapped_k, m_tuple)
    representatives = Vector{
        Tuple{SVector{D,Float64}, SVector{D,Float64}, NTuple{length(Q_vectors),Int}}
    }()

    # Maps arbitrary m combinations within truncation_limit
    # to the corresponding canonical
    canonical_mappings = Dict{
        NTuple{length(Q_vectors), Int}, NTuple{length(Q_vectors), Int}
    }()

    # Stores which duplicate m combinations got aliased to a representative
    aliased_lists = Vector{Vector{NTuple{length(Q_vectors), Int}}}()

    # Precompute integer ranges
    ranges = ntuple(_ -> -truncation_limit:truncation_limit, length(Q_vectors))

    for m_tuple in Iterators.product(ranges...)
        # Compute unwrapped k_Q
        kQ = zero(SVector{D,Float64})
        for (mi, Qi) in zip(m_tuple, Q_vectors)
            kQ += mi * Qi
        end

        # Wrap into BZ
        kQ_wrapped = wrap_to_BZ(kQ, momentum_domain)

        found_duplicate = false
        duplicate_index = 0

        # Compare against all existing representatives
        for (idx, (k_old_wrapped, _, _)) in enumerate(representatives)

            # Compute torus difference
            diff = wrap_to_BZ(kQ_wrapped - k_old_wrapped, momentum_domain)

            if norm(diff) < tol
                found_duplicate = true
                duplicate_index = idx
                break
            end
        end

        if found_duplicate
            k_old_wrapped, k_old_unwrapped, m_tuple_old = representatives[duplicate_index]

            # Keep representative with minimal unwrapped norm
            if norm(kQ) < norm(k_old_unwrapped)
                representatives[duplicate_index] = (kQ_wrapped, kQ, m_tuple)
                existing_aliased_m_tuples = aliased_lists[duplicate_index]
                for aliased_m_tuple in existing_aliased_m_tuples
                    canonical_mappings[aliased_m_tuple] = m_tuple
                end
                canonical_mappings[m_tuple_old] = m_tuple
                canonical_mappings[m_tuple] = m_tuple
                push!(existing_aliased_m_tuples, m_tuple_old)
            else
                push!(aliased_lists[duplicate_index], m_tuple)
                canonical_mappings[m_tuple] = m_tuple_old
            end
        else
            push!(representatives, (kQ_wrapped, kQ, m_tuple))
            push!(aliased_lists, [])
            canonical_mappings[m_tuple] = m_tuple
        end
    end

    # Extract only m combinations
    m_combs = map(x -> x[3], representatives)

    return m_combs, canonical_mappings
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
    @unpack iorbs = problem.settings
    folding_tens = get_folding_tensor(problem)
    ikr, ifold = get_folding_indices(problem)

    ikr_p = prime(ikr)
    ikr_pp = prime(ikr_p)
    
    folding_tens_p = prime(folding_tens)

    tens_relabled = replaceind(tens, ikr, ikr_pp)

    diagonalize_kr_tens = ITensor(ikr, ikr_p, ikr_pp)
    for ikr_val in eachval(ikr)
        diagonalize_kr_tens += onehots((ikr, ikr_p, ikr_pp), (ikr_val, ikr_val, ikr_val))
    end

    split_kr_tens = tens_relabled * diagonalize_kr_tens

    return split_kr_tens * folding_tens * folding_tens_p
end

function fold_full_tensor(problem::HFProblem, tens::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    iorbs_p = map(prime, iorbs)
    
    momentum_indices = get_momentum_indices(momentum_grid)
    ikr, ifold = get_folding_indices(problem)
    folding_map, _ = get_folding_maps(problem)

    result = ITensor(ComplexF64, ikr, ifold, ifold', iorbs..., iorbs_p...)
    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        ikr_val, ifold_val = folding_map[ik_vals]
        tens_block = tens * onehots(momentum_indices, ik_vals)
        result += onehots((ikr, ifold, ifold'), (ikr_val, ifold_val, ifold_val)) * tens_block
    end

    return result
end
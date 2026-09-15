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
        RBZ_folds=Dict{Int, Vector{Int}}([kr_idx => [1]]),
        RBZ_points=collect(k_points),
        folding_index=folding_index,
        combiner_tens=combiner_tens,
        momentum_conservation_tens=momentum_conservation_tens
    )
end

function compute_RBZ_unfolding(
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_structure = problem
    @unpack momentum_grid = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)

    Q_vectors = momentum_structure.Qs
    truncation_limit = momentum_structure.truncation_limit

    # Type of a Q-lattice offset vector.
    MType = NTuple{N_fold, Int}

    RBZ_points = SVector{D, Float64}[]
    RBZ_coupling_counts = Int[]

    # During the first pass, do not assign local folding indices yet.
    #
    # Store
    #     ik_vals -> (ikr, m)
    #
    # where m satisfies
    #
    #     k_red = wrap(k_FBZ + sum_i m_i Q_i).
    folding_m_map =
        Dict{NTuple{N, Int}, Tuple{Int, MType}}()

    # Collect the m values actually present at each RBZ point.
    RBZ_m_sets = Set{MType}[]

    # Identify unique Q-lattice points within the truncation limit
    # and map equivalent Q-lattice vectors to canonical ones.
    m_combs, canonical_mappings =
        generate_minimal_Q_lattice(
            momentum_grid.domain,
            Q_vectors,
            truncation_limit
        )

    # ------------------------------------------------------------------
    # First pass:
    #   1. Determine the RBZ representative of every FBZ gridpoint.
    #   2. Determine its Q-lattice displacement m.
    #   3. Collect the m values separately for each RBZ point.
    # ------------------------------------------------------------------

    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)

        orbit = Vector{SVector{D, Float64}}(undef, length(m_combs))

        for (i, m_vals) in enumerate(m_combs)
            Q_terms = [
                m * Q for (m, Q) in zip(m_vals, Q_vectors)
            ]

            k_point = k + reduce(+, Q_terms)
            orbit[i] = wrap_to_BZ(k_point, momentum_grid.domain)
        end

        # Determine whether this orbit already has an RBZ representative.
        matching_RBZ_idx = findfirst(
            rk -> any(
                ok -> all(isapprox.(rk, ok)),
                orbit
            ),
            RBZ_points
        )

        local m_vals

        if matching_RBZ_idx === nothing
            # Choose the minimum-norm member of the orbit as the
            # representative of this RBZ equivalence class.
            orbit_norms = map(norm, orbit)
            _, min_norm_idx = findmin(orbit_norms)

            m_vals = m_combs[min_norm_idx]
            min_norm_k = orbit[min_norm_idx]

            push!(RBZ_points, min_norm_k)
            push!(RBZ_coupling_counts, 1)
            push!(RBZ_m_sets, Set{MType}())

            matching_RBZ_idx = length(RBZ_points)

        else
            # Find the Q-lattice shift taking this FBZ point to the
            # already-selected RBZ representative.
            m_comb_idx = findfirst(
                ok -> all(
                    isapprox.(
                        RBZ_points[matching_RBZ_idx],
                        ok
                    )
                ),
                orbit
            )

            if m_comb_idx === nothing
                throw(
                    ErrorException(
                        "Inconsistent equivalence during folding"
                    )
                )
            end

            m_vals = m_combs[m_comb_idx]
            RBZ_coupling_counts[matching_RBZ_idx] += 1
        end

        # Force the representation into the statically-known tuple type.
        m_tuple = ntuple(
            i -> Int(m_vals[i]),
            N_fold
        )

        folding_m_map[ik_vals] =
            (matching_RBZ_idx, m_tuple)

        push!(
            RBZ_m_sets[matching_RBZ_idx],
            m_tuple
        )
    end

    # ------------------------------------------------------------------
    # Construct LOCAL fold <-> m maps.
    #
    # Local fold indices start again at 1 at every RBZ point.
    # ------------------------------------------------------------------

    RBZ_fold_to_m = Vector{Vector{MType}}(
        undef,
        length(RBZ_points)
    )

    RBZ_m_to_fold = Vector{Dict{MType, Int}}(
        undef,
        length(RBZ_points)
    )

    for ikr in eachindex(RBZ_points)
        m_values = collect(RBZ_m_sets[ikr])

        # Give the local fold indices a deterministic ordering.
        #
        # Small-|m| folds come first; ties are lexicographic.
        sort!(
            m_values;
            by = m -> (sum(abs2, m), m...)
        )

        RBZ_fold_to_m[ikr] = m_values

        RBZ_m_to_fold[ikr] = Dict(
            m => ifold
            for (ifold, m) in enumerate(m_values)
        )
    end

    # ------------------------------------------------------------------
    # Build the actual FBZ <-> (RBZ, local fold) maps.
    # ------------------------------------------------------------------

    folding_map =
        Dict{NTuple{N, Int}, Tuple{Int, Int}}()

    unfolding_map =
        Dict{Tuple{Int, Int}, NTuple{N, Int}}()

    for (ik_vals, (ikr, m_vals)) in folding_m_map
        ifold = RBZ_m_to_fold[ikr][m_vals]

        folding_map[ik_vals] = (ikr, ifold)

        key = (ikr, ifold)

        # This should be one-to-one. If it is not, then two FBZ
        # gridpoints have been assigned to the same local fold.
        if haskey(unfolding_map, key)
            throw(
                ErrorException(
                    "Multiple FBZ points map to RBZ point $ikr, " *
                    "local fold $ifold. Existing point: " *
                    "$(unfolding_map[key]), new point: $ik_vals, " *
                    "m = $m_vals"
                )
            )
        end

        unfolding_map[key] = ik_vals
    end

    # Local folding index for each RBZ point.
    folding_indices = [
        Index(
            length(RBZ_fold_to_m[ikr]),
            "fold,kr=$ikr"
        )
        for ikr in eachindex(RBZ_points)
    ]

    # ------------------------------------------------------------------
    # Local combiners.
    #
    # combiner_tens[ikr] maps the original momentum indices to the
    # local folding index at RBZ point ikr.
    #
    # There is no reduced-k Index here: the vector index `ikr` plays
    # that role.
    # ------------------------------------------------------------------

    combiner_tens = Vector{ITensor}(
        undef,
        length(RBZ_points)
    )

    for ikr in eachindex(RBZ_points)
        ifold = folding_indices[ikr]

        C = ITensor(momentum_indices..., ifold)

        for fold_val in 1:dim(ifold)
            ik_vals = unfolding_map[(ikr, fold_val)]

            C += onehots(
                (momentum_indices..., ifold),
                (ik_vals..., fold_val)
            )
        end

        combiner_tens[ikr] = C
    end

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    uncoupled_frac =
        count(==(1), RBZ_coupling_counts) /
        length(RBZ_coupling_counts)

    if uncoupled_frac > 0.5
        println(
            "WARNING: A high fraction ($uncoupled_frac) of points " *
            "in the reduced Brillouin zone have only one " *
            "corresponding first Brillouin zone point. " *
            "Symmetry-breaking pseudobands may be weakly or entirely " *
            "uncoupled, leading to slow convergence or not finding " *
            "a symmetry-breaking minimum."
        )
    end

    mean_coupling = mean(RBZ_coupling_counts)

    if mean_coupling < 2
        println(
            "WARNING: The average number of first Brillouin zone " *
            "points for each reduced Brillouin zone point is low " *
            "($mean_coupling). Symmetry-breaking pseudobands may be " *
            "weakly or entirely uncoupled, leading to slow convergence " *
            "or not finding a symmetry-breaking minimum."
        )
    end

    println("Folding done!")

    return MomentumFolding(
        folding_map = folding_map,
        unfolding_map = unfolding_map,
        RBZ_points = RBZ_points,

        RBZ_fold_to_m = RBZ_fold_to_m,
        RBZ_m_to_fold = RBZ_m_to_fold,

        folding_indices = folding_indices,
        combiner_tens = combiner_tens,

        canonical_mappings = canonical_mappings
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

function get_RBZ_points(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.RBZ_points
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

function get_fold_offset_maps(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.RBZ_fold_to_m, momentum_folding.RBZ_m_to_fold
end

function get_folding_indices(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.folding_indices
end

function get_canonical_folding(problem::HFProblem)
    momentum_folding = memoize_field!(problem.cache, :momentum_folding) do 
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return momentum_folding.canonical_mappings
end

function fold_full_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    tens::FullTensor{N}
) where {
    D,
    N,
    N_fold,
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    folding_indices = get_folding_indices(problem)
    folding_map, _ = get_folding_maps(problem)

    momentum_indices = get_momentum_indices(momentum_grid)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    nkr = length(folding_indices)

    # Create one appropriately-sized tensor for each RBZ point.
    result_tensors = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]

        result_tensors[ikr] = ITensor(
            ComplexF64,
            ifold,
            prime(ifold),
            orb_inds...,
            orb_inds_p...
        )
    end

    # Each original FBZ momentum belongs to exactly one
    # (RBZ point, local fold) pair.
    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        ikr, α = folding_map[ik_vals]

        ifold = folding_indices[ikr]

        # Extract the orbital-space block at this FBZ momentum.
        tens_block = tens.tensor * onehots(
            momentum_indices,
            ik_vals
        )

        # Place it on the corresponding diagonal local folding sector.
        result_tensors[ikr] +=
            tens_block *
            onehot(ifold => α) *
            onehot(prime(ifold) => α)
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

function get_momentum_conserving_fold(
    problem::HFProblem{D, N, MG, P, HT, MS},
    Δm13::NTuple{N_fold, Int}, ikr_src::Int, α2::Int
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    RBZ_fold_to_m, RBZ_m_to_fold = get_fold_offset_maps(problem)
    canonical_mappings = get_canonical_folding(problem)

    m2 = RBZ_fold_to_m[ikr_src][α2]

    m4_raw = ntuple(i -> Δm13[i] + m2[i], N_fold)

    m_to_fold = RBZ_m_to_fold[ikr_src]

    α4 = get(m_to_fold, m4_raw, nothing)
    if α4 !== nothing
        return α4
    end

    m4 = get(canonical_mappings, m4_raw, nothing)
    if m4 === nothing
        return nothing
    end

    return get(m_to_fold, m4, nothing)
end
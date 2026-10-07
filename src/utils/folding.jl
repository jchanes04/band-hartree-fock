using Parameters, Statistics, StaticArrays
using ..BandHartreeFock

function wrap_to_BZ(k::SVector{D, Float64}, momentum_domain::LatticeBZ{D}) where D
    reciprocal_basis = momentum_domain.reciprocal_basis

    reciprocal_matrix = hcat(map(collect, reciprocal_basis)...)

    reciprocal_coords = reciprocal_matrix \ collect(k)
    wrapped_coords = reciprocal_coords .- round.(reciprocal_coords)
    return SVector((reciprocal_matrix * wrapped_coords)...)
end

function wrap_to_BZ(k::SVector{D, Float64}, momentum_domain::ContinuumDomain{D}) where D
    return k
end

function compute_RBZ_unfolding(
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid = problem.settings

    gridpoints = get_momentum_gridpoints(momentum_grid)

    # In the uniform case every FBZ point is its own RBZ point,
    # with a single local fold value.
    folding_map = Dict(
        ik_vals => (ikr, 1)
        for (ikr, (ik_vals, _)) in enumerate(gridpoints)
    )

    unfolding_map = Dict(
        (ikr, 1) => ik_vals
        for (ikr, (ik_vals, _)) in enumerate(gridpoints)
    )

    RBZ_points = [
        k
        for (_, k) in gridpoints
    ]

    # There are no Q vectors in the uniform case, so the unique
    # Q-lattice offset is the empty tuple ().
    RBZ_fold_to_m = [
        [()]
        for _ in eachindex(RBZ_points)
    ]

    RBZ_m_to_fold = [
        Dict(() => 1)
        for _ in eachindex(RBZ_points)
    ]

    # Folding indices are local to each RBZ point, exactly as in
    # the FoldedMomentum representation.
    folding_indices = [
        Index(1, "fold,kr=$ikr")
        for ikr in eachindex(RBZ_points)
    ]

    canonical_mappings = Dict(
        () => ()
    )

    folding_fields = (;
        folding_map = folding_map,
        unfolding_map = unfolding_map,
        RBZ_points = RBZ_points,
        RBZ_fold_to_m = RBZ_fold_to_m,
        RBZ_m_to_fold = RBZ_m_to_fold,
        folding_indices = folding_indices,
        canonical_mappings = canonical_mappings
    )
    interaction_fields = _interaction_geometry(folding_fields, momentum_grid, problem.momentum_structure)
    return MomentumFolding(;folding_fields..., interaction_fields...)
end

function compute_RBZ_unfolding(
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D, N, NF, MG, P, HT,
    MS <: FoldedMomentum{NF, D}
}
    @unpack momentum_structure = problem
    @unpack momentum_grid = problem.settings

    Q_vectors = momentum_structure.Qs
    truncation_limit = momentum_structure.truncation_limit
    k_tol = momentum_structure.k_tol

    # Function which chooses which point of an k orbit is the rep
    select_representative = if momentum_structure.select_representative === nothing
        select_min_norm
    else
        momentum_structure.select_representative
    end

    # Type of a Q-lattice offset vector.
    FoldOffset = NTuple{NF, Int}

    RBZ_points = SVector{D, Float64}[]
    RBZ_coupling_counts = Int[]

    # During the first pass, do not assign local folding indices yet.
    #
    # Store
    #
    #     ik_vals -> (ikr, m)
    #
    # where m satisfies
    #
    #     k_red = wrap(k_FBZ + sum_i m_i Q_i).
    folding_m_map =
        Dict{NTuple{N, Int}, Tuple{Int, FoldOffset}}()

    # Collect the m values actually present at each RBZ point.
    RBZ_m_sets = Set{FoldOffset}[]

    # Identify unique Q-lattice points within the truncation limit
    # and map equivalent Q-lattice vectors to canonical ones.
    fold_offsets, canonical_mappings =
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
        orbit = Vector{SVector{D, Float64}}(undef, length(fold_offsets))

        for (i, m_vals) in enumerate(fold_offsets)
            Q_terms = [
                m * Q for (m, Q) in zip(m_vals, Q_vectors)
            ]

            k_point = k + reduce(+, Q_terms)
            orbit[i] = wrap_to_BZ(k_point, momentum_grid.domain)
        end

        # Determine whether this orbit already has an RBZ representative.
        matching_RBZ_idx = findfirst(
            rk -> any(
                ok -> norm(rk - ok) <= k_tol,
                orbit
            ),
            RBZ_points
        )

        local m_vals

        if matching_RBZ_idx === nothing
            selected_idx = select_representative(orbit)

            m_vals = fold_offsets[selected_idx]
            representative_k = orbit[selected_idx]

            push!(RBZ_points, representative_k)
            push!(RBZ_coupling_counts, 1)
            push!(RBZ_m_sets, Set{FoldOffset}())

            matching_RBZ_idx = length(RBZ_points)
        else
            # Find the Q-lattice shift taking this FBZ point to the
            # already-selected RBZ representative.
            orbit_match_idx = findfirst(
                ok -> norm(
                    RBZ_points[matching_RBZ_idx] - ok
                ) <= k_tol,
                orbit
            )

            if orbit_match_idx === nothing
                throw(
                    ErrorException(
                        "Inconsistent equivalence during folding"
                    )
                )
            end

            m_vals = fold_offsets[orbit_match_idx]
            RBZ_coupling_counts[matching_RBZ_idx] += 1
        end

        # Force the representation into the statically-known tuple type.
        m_tuple = ntuple(
            i -> Int(m_vals[i]),
            NF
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

    RBZ_fold_to_m = Vector{Vector{FoldOffset}}(
        undef,
        length(RBZ_points)
    )

    RBZ_m_to_fold = Vector{Dict{FoldOffset, Int}}(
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

    folding_map = Dict{NTuple{N, Int}, Tuple{Int, Int}}()

    unfolding_map = Dict{Tuple{Int, Int}, NTuple{N, Int}}()

    for (ik_vals, (ikr, m_vals)) in folding_m_map
        ifold = RBZ_m_to_fold[ikr][m_vals]

        folding_map[ik_vals] = (ikr, ifold)

        key = (ikr, ifold)

        # This should be one-to-one. If it is not, then two FBZ
        # gridpoints have been assigned to the same local fold.
        if haskey(unfolding_map, key)
            throw(ErrorException(
                "Multiple FBZ points map to RBZ point $ikr, " *
                "local fold $ifold. Existing point: " *
                "$(unfolding_map[key]), new point: $ik_vals, " *
                "m = $m_vals"
            ))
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

    folding_fields = (;
        folding_map = folding_map,
        unfolding_map = unfolding_map,
        RBZ_points = RBZ_points,
        RBZ_fold_to_m = RBZ_fold_to_m,
        RBZ_m_to_fold = RBZ_m_to_fold,
        folding_indices = folding_indices,
        canonical_mappings = canonical_mappings
    )
    interaction_fields = _interaction_geometry(folding_fields, momentum_grid, problem.momentum_structure)
    return MomentumFolding(;folding_fields..., interaction_fields...)
end

function select_min_norm(orbit::SVector{D, Float64}) where D
    # Choose the minimum-norm member of the orbit as the
    # representative of this RBZ equivalence class.
    orbit_norms = map(norm, orbit)
    _, min_norm_idx = findmin(orbit_norms)

    return min_norm_idx
end

# Choose the orbit representative with the smallest momentum norm.
select_min_norm(orbit::AbstractVector{<:SVector}) = argmin(norm.(orbit))

# Identify unique Q-lattice points modulo the Brillouin zone.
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
            periodic_difference = wrap_to_BZ(kQ_wrapped - k_old_wrapped, momentum_domain)

            if norm(periodic_difference) < tol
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
    fold_offsets = map(x -> x[3], representatives)

    return fold_offsets, canonical_mappings
end

function get_RBZ_points(problem::HFProblem)
    folding = memoize_field!(problem.cache, :momentum_folding) do
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return folding.RBZ_points
end

function get_folding_maps(problem::HFProblem)
    folding = memoize_field!(problem.cache, :momentum_folding) do
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return folding.folding_map, folding.unfolding_map
end

function get_fold_offset_maps(problem::HFProblem)
    folding = memoize_field!(problem.cache, :momentum_folding) do
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return folding.RBZ_fold_to_m, folding.RBZ_m_to_fold
end

function get_folding_indices(problem::HFProblem)
    folding = memoize_field!(problem.cache, :momentum_folding) do
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return folding.folding_indices
end

function get_canonical_folding(problem::HFProblem)
    folding = memoize_field!(problem.cache, :momentum_folding) do
        momentum_folding = compute_RBZ_unfolding(problem)
        return momentum_folding
    end
    return folding.canonical_mappings
end

function fold_full_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    tens::FullTensor{N}
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    folding_indices = get_folding_indices(problem)
    folding_map, _ = get_folding_maps(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    # One folded tensor block per RBZ point.
    result_tensors = [
        ITensor(
            ComplexF64,
            ifold,
            ifold',
            orb_inds...,
            orb_inds_p...
        )
        for ifold in folding_indices
    ]

    # FullTensor blocks are stored in the same order as
    # get_momentum_gridpoints(momentum_grid).
    for (iblock, (ik_vals, _)) in
        enumerate(get_momentum_gridpoints(momentum_grid))

        ikr, fold_val = folding_map[ik_vals]

        ifold = folding_indices[ikr]

        tens_block = tens.tensors[iblock]

        # The original FullTensor is momentum-diagonal, so after
        # folding it occupies only diagonal folding sectors.
        result_tensors[ikr] += tens_block * onehots((ifold, ifold'), (fold_val, fold_val))
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

# Find the source fold satisfying momentum conservation, including periodic wrapping.
function get_momentum_conserving_fold(
    problem::HFProblem{D, N, MG, P, HT, MS},
    Δm13::NTuple{N_fold, Int}, ikr_src::Int, α2::Int
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    get_folding_indices(problem)
    return _get_momentum_conserving_fold(problem.cache.momentum_folding,
        problem.settings.momentum_grid.domain,problem.momentum_structure,Δm13,ikr_src,α2)
end

# Resolve a conserved source fold directly from geometry without accessing a problem cache.
function _get_momentum_conserving_fold(folding::Union{MomentumFolding,NamedTuple},
    domain::MomentumDomain,structure::FoldedMomentum{N_fold},
    Δm13::NTuple{N_fold,Int},ikr_src::Int,α2::Int) where N_fold
    RBZ_fold_to_m, RBZ_m_to_fold = folding.RBZ_fold_to_m, folding.RBZ_m_to_fold
    canonical_mappings = folding.canonical_mappings

    m2 = RBZ_fold_to_m[ikr_src][α2]

    m4_raw = ntuple(i -> Δm13[i] + m2[i], N_fold)

    m_to_fold = RBZ_m_to_fold[ikr_src]

    α4 = get(m_to_fold, m4_raw, nothing)
    if α4 !== nothing
        return α4
    end

    m4 = get(canonical_mappings, m4_raw, nothing)
    if m4 !== nothing
        α4 = get(m_to_fold,m4,nothing)
        α4 === nothing || return α4
    end
    # Sums of retained offsets can lie outside the truncation range used to
    # build canonical_mappings. On a lattice BZ they can still be equivalent
    # to a physically present fold (e.g. a three-fold orbit with m4_raw=3).
    domain isa LatticeBZ || return nothing
    Qs = structure.Qs
    displacement = mapreduce(i -> m4_raw[i]*Qs[i],+,1:N_fold)
    for (a,m) in enumerate(RBZ_fold_to_m[ikr_src])
        candidate = mapreduce(i -> m[i]*Qs[i],+,1:N_fold)
        norm(wrap_to_BZ(displacement-candidate,domain)) <= structure.k_tol && return a
    end
    return nothing
end

# Compute physical momentum indices and the single zero-transfer channel for uniform folding.
function _interaction_geometry(folding::NamedTuple, grid::MomentumGrid, ::UniformMomentum)
    grid_linear_indices = Dict(
        ik_vals => momentum_idx
        for (momentum_idx, (ik_vals, _)) in enumerate(get_momentum_gridpoints(grid))
    )
    RBZ_momentum_indices = [
        [grid_linear_indices[folding.unfolding_map[(kr_idx, 1)]]]
        for kr_idx in eachindex(folding.folding_indices)
    ]
    output_channels = [
        ones(Int, 1, 1)
        for _ in eachindex(folding.folding_indices)
    ]
    sources = [
        [(RBZ_momentum_indices[kr_idx][1], kr_idx, 1, 1)
        for kr_idx in eachindex(folding.folding_indices)]
    ]
    return (;RBZ_momentum_indices, output_channels, sources)
end

# Compute transfer-channel scatter and gather fields without modifying the folding input.
function _interaction_geometry(
    folding::NamedTuple, grid::MomentumGrid,
    structure::FoldedMomentum{NF}
) where NF
    folding_indices = folding.folding_indices
    grid_linear_indices = Dict(
        ik_vals => momentum_idx
        for (momentum_idx, (ik_vals, _)) in enumerate(get_momentum_gridpoints(grid))
    )
    RBZ_momentum_indices = [
        [
            grid_linear_indices[folding.unfolding_map[(kr_idx, fold_idx)]]
            for fold_idx in 1:dim(ifold)
        ] for (kr_idx, ifold) in enumerate(folding_indices)
    ]

    channel_ids = Dict{NTuple{NF, Int}, Int}()
    output_channels = [
        Matrix{Int}(undef, dim(ifold), dim(ifold))
        for ifold in folding_indices
    ]
    for kr_idx in eachindex(folding_indices),
        fold_row in 1:dim(folding_indices[kr_idx]),
        fold_col in 1:dim(folding_indices[kr_idx])

        offsets = folding.RBZ_fold_to_m[kr_idx]
        offset_diff = ntuple(q_idx -> offsets[fold_row][q_idx] - offsets[fold_col][q_idx], NF)
        output_channels[kr_idx][fold_row, fold_col] = get!(channel_ids, offset_diff, length(channel_ids)+1)
    end
    sources = [NTuple{4, Int}[] for _ in 1:length(channel_ids)]
    for (offset_diff, channel_idx) in channel_ids, kr_idx in eachindex(folding_indices), source_fold_col in 1:dim(folding_indices[kr_idx])
        source_fold_row = _get_momentum_conserving_fold(
            folding,
            grid.domain,
            structure,
            offset_diff,
            kr_idx,
            source_fold_col
        )
        source_fold_row === nothing && continue
        push!(
            sources[channel_idx],
            (
                RBZ_momentum_indices[kr_idx][source_fold_row],
                kr_idx,
                source_fold_row,
                source_fold_col
            )
        )
    end
    return (;RBZ_momentum_indices, output_channels, sources)
end

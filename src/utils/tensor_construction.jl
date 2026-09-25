using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: CentralInteraction, AbstractInteraction

function construct_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    wavefunctions::Vector{ITensor},
    mixings::Vector{Vector{Float64}}
) where {
    D, N, N_fold,
    MG <: MomentumGrid,
    P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    nkr = length(folding_indices)

    length(wavefunctions) == nkr || throw(
        DimensionMismatch(
            "Expected $nkr wavefunction blocks, " *
            "got $(length(wavefunctions))."
        )
    )

    length(mixings) == nkr || throw(
        DimensionMismatch(
            "Expected $nkr mixing vectors, " *
            "got $(length(mixings))."
        )
    )

    ρ_tensors = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        U = wavefunctions[ikr]

        ifold = folding_indices[ikr]

        # U has indices (iorbs..., iband).
        iband = uniqueind(U, (orb_inds..., ifold))
        if iband === nothing
            throw(ErrorException("Failed to find common index of diagonalized tensors"))
        end

        occupations = mixings[ikr]

        length(occupations) == dim(iband) || throw(
            DimensionMismatch(
                "RBZ block $ikr has $(dim(iband)) bands, " *
                "but $(length(occupations)) occupation values."
            )
        )

        # ------------------------------------------------------------
        # Construct the diagonal occupation matrix
        #
        #     F_nm = f_n δ_nm
        #
        # with indices (iband, iband').
        # ------------------------------------------------------------

        F = ITensor(Float64, iband, iband')

        for n in eachval(iband)
            F[
                iband => n,
                iband' => n
            ] = occupations[n]
        end

        # ------------------------------------------------------------
        # Construct U†.
        #
        # U has indices
        #
        #     (ifold, orb..., iband)
        #
        # and U† should have
        #
        #     (ifold', orb'..., iband').
        #
        # Since ITensor indices have no row/column ordering, taking the
        # adjoint means:
        #
        #   1. conjugate coefficients
        #   2. relabel physical and band indices with primes
        # ------------------------------------------------------------

        U_dag = conj(
            replaceinds(
                U,
                (ifold, orb_inds..., iband),
                (ifold', orb_inds_p..., iband')
            )
        )

        # ------------------------------------------------------------
        # ρ = U F U†
        #
        # Resulting indices:
        #
        #     (ifold, orb..., ifold', orb'...)
        #
        # i.e. exactly one local folded density-matrix block.
        # ------------------------------------------------------------

        ρ_tensors[ikr] = U * F * U_dag
    end

    return FullFoldedTensor(
        tensors = ρ_tensors
    )
end

function construct_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    wavefunctions::Vector{ITensor},
    mixings::Vector{Vector{Float64}}
) where {
    D, N,
    MG <: MomentumGrid, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack iorbs, = problem.settings

    if length(wavefunctions) != length(mixings)
        throw(DimensionMismatch(
            "wavefunctions and mixings must have the same number of momentum blocks"
        ))
    end

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    ρ_blocks = Vector{ITensor}(undef, length(wavefunctions))

    for ik in eachindex(wavefunctions)
        U = wavefunctions[ik]

        # U has indices (iorbs..., iband).
        iband = uniqueind(U, orb_inds)
        if iband === nothing
            throw(ErrorException("Failed to find common index of diagonalized tensors"))
        end

        length(mixings[ik]) == dim(iband) ||
            throw(DimensionMismatch(
                "Mixing vector at momentum block $ik has length " *
                "$(length(mixings[ik])), but there are $(dim(iband)) bands"
            ))

        # Diagonal occupation/mixing matrix in the band basis.
        mixing_mat = sum(
            mixings[ik][iband_val] *
            onehots((iband, iband'), (iband_val, iband_val))
            for iband_val in eachval(iband)
        )

        # U† has indices (iorbs'..., iband').
        U_dag = conj(
            replaceinds(
                U,
                (orb_inds..., iband),
                (orb_inds_p..., iband')
            )
        )

        # ρ(k) = U(k) n(k) U†(k)
        ρ_blocks[ik] = U * mixing_mat * U_dag
    end

    return FullTensor{N}(
        tensors = ρ_blocks
    )
end

function zero_full_tensor(T::FullTensor{N}) where {N}
    return FullTensor{N}(
        tensors = [0 * T_k for T_k in T.tensors]
    )
end

function zero_full_tensor(T::FullFoldedTensor)
    return FullFoldedTensor(
        tensors = [0 * T_k for T_k in T.tensors]
    )
end

function compute_fock_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    folding_indices = get_folding_indices(problem)
    _, unfolding_map = get_folding_maps(problem)
    RBZ_fold_to_m, _ = get_fold_offset_maps(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    momentum_gridpoints = get_momentum_gridpoints(momentum_grid)
    num_gridpoints = length(momentum_gridpoints)
    inv_num_gridpoints = inv(num_gridpoints)

    V = problem.interaction.values

    nkr = length(folding_indices)

    length(ρ_tens.tensors) == nkr || throw(
        DimensionMismatch(
            "Density matrix has $(length(ρ_tens.tensors)) RBZ blocks, " *
            "expected $nkr."
        )
    )

    # ------------------------------------------------------------------
    # 1. Logical momentum coordinate -> linear FBZ momentum index
    # ------------------------------------------------------------------

    momentum_block_map = Dict(
        ik_vals => ik
        for (ik, (ik_vals, _)) in enumerate(momentum_gridpoints)
    )

    # Materialize the fold values once. This also lets the rest of the
    # routine work mostly with ordinary integer positions iα.
    fold_vals = [
        collect(eachval(ifold))
        for ifold in folding_indices
    ]

    # ------------------------------------------------------------------
    # 2. Precompute all fold selectors
    # ------------------------------------------------------------------

    fold_onehots = Vector{Vector{ITensor}}(undef, nkr)
    fold_onehots_p = Vector{Vector{ITensor}}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]
        ifold_p = prime(ifold)
        vals = fold_vals[ikr]

        fold_onehots[ikr] = [
            onehot(ifold => α)
            for α in vals
        ]

        fold_onehots_p[ikr] = [
            onehot(ifold_p => α)
            for α in vals
        ]
    end

    # ------------------------------------------------------------------
    # 3. Precompute (ikr, fold-position) -> linear FBZ momentum index
    #
    # This removes:
    #
    #     unfolding_map[(ikr, α)]
    #     momentum_block_map[...]
    #
    # from all later loops.
    # ------------------------------------------------------------------

    fold_to_ik = Vector{Vector{Int}}(undef, nkr)

    for ikr in 1:nkr
        vals = fold_vals[ikr]
        inds = Vector{Int}(undef, length(vals))

        for (iα, α) in enumerate(vals)
            ik_vals = unfolding_map[(ikr, α)]
            inds[iα] = momentum_block_map[ik_vals]
        end

        fold_to_ik[ikr] = inds
    end

    # We occasionally get α4 itself back from
    # get_momentum_conserving_fold, so construct a cheap local mapping
    # from the fold value to its ordinary integer array position.
    fold_to_pos = [
        Dict(α => iα for (iα, α) in enumerate(vals))
        for vals in fold_vals
    ]

    # ------------------------------------------------------------------
    # 4. Slice every density-matrix fold block exactly once
    #
    # rho_blocks[ikr][i4, i2] is the orbital ITensor
    #
    #     ρ_{α4, α2}
    #
    # Previously this contraction was performed deep inside the Fock
    # summation, potentially many times for the same pair.
    # ------------------------------------------------------------------

    ρ_blocks = Vector{Matrix{ITensor}}(undef, nkr)

    for ikr in 1:nkr
        vals = fold_vals[ikr]
        nf = length(vals)

        ρ_src = ρ_tens.tensors[ikr]

        blocks = Matrix{ITensor}(undef, nf, nf)

        rows = fold_onehots[ikr]
        cols = fold_onehots_p[ikr]

        for i4 in 1:nf, i2 in 1:nf
            blocks[i4, i2] =
                ρ_src *
                rows[i4] *
                cols[i2]
        end

        ρ_blocks[ikr] = blocks
    end

    # ------------------------------------------------------------------
    # 5. Determine the distinct Δm channels required by the output
    #
    # Many (α1, α3) output pairs share the same
    #
    #     Δm = m1 - m3.
    #
    # Record an integer channel number for each output pair.
    # ------------------------------------------------------------------

    Δm_type = NTuple{N_fold, Int}

    Δms = Δm_type[]
    Δm_to_channel = Dict{Δm_type, Int}()

    output_channels = Vector{Matrix{Int}}(undef, nkr)

    for ikr in 1:nkr
        vals = fold_vals[ikr]
        nf = length(vals)

        mvals = [
            RBZ_fold_to_m[ikr][α]
            for α in vals
        ]

        channels = Matrix{Int}(undef, nf, nf)

        for i1 in 1:nf, i3 in 1:nf
            m1 = mvals[i1]
            m3 = mvals[i3]

            Δm = ntuple(
                i -> m1[i] - m3[i],
                N_fold
            )

            channel = get!(Δm_to_channel, Δm) do
                push!(Δms, Δm)
                length(Δms)
            end

            channels[i1, i3] = channel
        end

        output_channels[ikr] = channels
    end

    # ------------------------------------------------------------------
    # 6. Precompute the allowed source terms for each Δm
    #
    # source_terms[c] contains
    #
    #     (ik4, ρ_42)
    #
    # for every source momentum contributing to channel c.
    #
    # Importantly, get_momentum_conserving_fold is now called only
    # once per (Δm, ikr_src, α2), NOT once for every output α1,α3.
    # ------------------------------------------------------------------

    source_terms = Vector{Vector{Tuple{Int, ITensor}}}(
        undef,
        length(Δms)
    )

    for (channel, Δm) in enumerate(Δms)
        terms = Tuple{Int, ITensor}[]

        # At most one valid α4 for each physical source momentum.
        sizehint!(terms, num_gridpoints)

        for ikr_src in 1:nkr
            vals = fold_vals[ikr_src]

            pos_map = fold_to_pos[ikr_src]
            ik_map = fold_to_ik[ikr_src]
            blocks = ρ_blocks[ikr_src]

            for (i2, α2) in enumerate(vals)
                α4 = get_momentum_conserving_fold(
                    problem,
                    Δm,
                    ikr_src,
                    α2
                )

                α4 === nothing && continue

                i4 = pos_map[α4]
                ik4 = ik_map[i4]

                push!(
                    terms,
                    (ik4, blocks[i4, i2])
                )
            end
        end

        source_terms[channel] = terms
    end

    # ------------------------------------------------------------------
    # 7. Construct Fock tensor
    #
    # The hot loop is now essentially just:
    #
    #     F_13 += V[ik1, ik4] * ρ_42
    #
    # Everything involving folding logic and slicing has already been
    # resolved.
    # ------------------------------------------------------------------

    result_tensors = Vector{ITensor}(undef, nkr)

    for ikr_out in 1:nkr
        ifold_out = folding_indices[ikr_out]
        ifold_out_p = prime(ifold_out)

        vals = fold_vals[ikr_out]
        nf = length(vals)

        ik_map = fold_to_ik[ikr_out]
        channels = output_channels[ikr_out]

        rows = fold_onehots[ikr_out]
        cols = fold_onehots_p[ikr_out]

        F_out = ITensor(
            ComplexF64,
            ifold_out,
            ifold_out_p,
            orb_inds...,
            orb_inds_p...
        )

        for i1 in 1:nf, i3 in 1:nf
            ik1 = ik_map[i1]
            channel = channels[i1, i3]

            F_13 = ITensor(
                ComplexF64,
                orb_inds...,
                orb_inds_p...
            )

            for (ik4, ρ_42) in source_terms[channel]
                F_13 += V[ik1, ik4] * ρ_42
            end

            F_13 *= inv_num_gridpoints

            F_out +=
                F_13 *
                rows[i1] *
                cols[i3]
        end

        result_tensors[ikr_out] = F_out
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

function compute_fock_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullTensor{N}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid = problem.settings

    num_gridpoints = get_num_gridpoints(momentum_grid)

    length(ρ_tens.tensors) == num_gridpoints || throw(
        DimensionMismatch(
            "Density matrix has $(length(ρ_tens.tensors)) momentum blocks, " *
            "expected $num_gridpoints."
        )
    )

    V_tens = problem.interaction.values

    result_tensors = Vector{ITensor}(undef, num_gridpoints)

    for ik in 1:num_gridpoints
        F_k = 0 * ρ_tens.tensors[ik]

        for ikp in 1:num_gridpoints
            F_k += V_tens[ik, ikp] * ρ_tens.tensors[ikp]
        end

        result_tensors[ik] = F_k / num_gridpoints
    end

    return FullTensor{N}(
        tensors = result_tensors
    )
end

function compute_hartree_tensor(
    problem::HFProblem{D, N, MG, P, HT},
    ρ_tens::Union{FullTensor, FullFoldedTensor}
) where {
    D, N,
    MG <: MomentumGrid, P,
    HT <: NoHartree
}
    return zero_full_tensor(ρ_tens)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(
    problem::HFProblem{D, N, MG, P, HT},
    ρ_tens::Union{FullTensor, FullFoldedTensor}
) where {
    D, N,
    MG <: MomentumGrid, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: NeutralizingBackground
}
    return zero_full_tensor(ρ_tens)
end

function compute_n_tens(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: FullHartree, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings
    folding_indices = get_folding_indices(problem)

    orb_inds = Tuple(values(iorbs))

    nkr = length(folding_indices)

    length(ρ_tens.tensors) == nkr || throw(
        DimensionMismatch(
            "Density matrix has $(length(ρ_tens.tensors)) RBZ blocks, " *
            "expected $nkr."
        )
    )

    # n_tens[ikr] has only
    #
    #     (ifold, ifold')
    #
    # and represents
    #
    #     n_{αβ}(k_r) = Σ_orb ρ_{αβ; orb,orb}(k_r).
    n_tens = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        n_k = ρ_tens.tensors[ikr]

        for iorb in orb_inds
            n_k *= delta(iorb, prime(iorb))
        end

        n_tens[ikr] = n_k
    end

    return n_tens
end

function compute_hartree_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: FullHartree, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    num_gridpoints = get_num_gridpoints(momentum_grid)

    folding = problem.cache.momentum_folding
    folding === nothing && error(
        "Momentum folding has not been computed."
    )
    folding_indices = get_folding_indices(problem)
    RBZ_fold_to_m, _ = get_fold_offset_maps(problem)
    _, unfolding_map = get_folding_maps(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    V_tens = problem.interaction.values

    n_tens = compute_n_tens(problem, ρ_tens)

    nkr = length(folding_indices)

    momentum_block_map = Dict(
        ik_vals => ik
        for (ik, (ik_vals, _)) in enumerate(
            get_momentum_gridpoints(momentum_grid)
        )
    )

    result_tensors = Vector{ITensor}(undef, nkr)

    # Hartree interaction is orbital-independent, so the output is
    # proportional to the identity in orbital space.
    orbital_delta = mapreduce(iorb -> delta(iorb, iorb'), *, orb_inds)

    # ------------------------------------------------------------
    # Output block:
    #
    #     H_H(k_r)_{α1 α3}
    #
    # For each output fold pair, sum the charge-density matrix
    # elements n_{α4 α2}(k_r') satisfying momentum conservation.
    # ------------------------------------------------------------

    for ikr_out in 1:nkr
        ifold_out = folding_indices[ikr_out]
        ifold_out_p = prime(ifold_out)

        fold_to_m_out = RBZ_fold_to_m[ikr_out]

        H_out = ITensor(
            ComplexF64,
            ifold_out, ifold_out_p, orb_inds..., orb_inds_p...
        )

        for α1 in eachval(ifold_out), α3 in eachval(ifold_out)

            # --------------------------------------------------------
            # Momentum transfer associated with the Hartree matrix
            # element α1 -> α3.
            # --------------------------------------------------------

            m1 = fold_to_m_out[α1]
            m3 = fold_to_m_out[α3]

            Δm13 = ntuple(i -> m1[i] - m3[i], N_fold)

            ik_vals_1 = unfolding_map[(ikr_out, α1)]
            ik_vals_3 = unfolding_map[(ikr_out, α3)]

            ik1 = momentum_block_map[ik_vals_1]
            ik3 = momentum_block_map[ik_vals_3]

            # --------------------------------------------------------
            # V(k1, k3)
            #
            # Unlike Fock, the Hartree potential depends only on the
            # two output momenta.
            # --------------------------------------------------------

            V_entry = V_tens[ik1, ik3]

            # --------------------------------------------------------
            # Sum charge density at the matching momentum transfer:
            #
            #     Σ_{k_r', α2, α4}
            #         n_{α4 α2}(k_r')
            #
            # subject to
            #
            #     m1 + m2 = m3 + m4.
            # --------------------------------------------------------

            density_sum = zero(ComplexF64)

            for ikr_src in 1:nkr
                ifold_src = folding_indices[ikr_src]
                ifold_src_p = prime(ifold_src)

                n_src = n_tens[ikr_src]

                for α2 in eachval(ifold_src)
                    α4 = get_momentum_conserving_fold(
                        problem,
                        Δm13, ikr_src, α2
                    )

                    α4 === nothing && continue

                    density_sum += n_src[
                        ifold_src => α4,
                        ifold_src_p => α2
                    ]
                end
            end

            # --------------------------------------------------------
            # Insert this folding-space matrix element.
            #
            # Hartree is proportional to identity in orbital space.
            # --------------------------------------------------------

            H_out += (V_entry * density_sum / num_gridpoints) * orbital_delta *
                onehot(ifold_out => α1) * onehot(ifold_out_p => α3)
        end

        result_tensors[ikr_out] = H_out
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

function compute_n_tens(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullTensor{N}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: FullHartree, MS <: UniformMomentum
}
    @unpack iorbs = problem.settings

    orb_inds = Tuple(values(iorbs))

    n_tens = Vector{ComplexF64}(undef, length(ρ_tens.tensors))

    for ik in eachindex(ρ_tens.tensors)
        n_k = ρ_tens.tensors[ik]

        for iorb in orb_inds
            n_k *= delta(iorb, prime(iorb))
        end

        n_tens[ik] = scalar(n_k)
    end

    return n_tens
end

function compute_hartree_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_tens::FullTensor{N}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: FullHartree, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs = problem.settings

    orb_inds = Tuple(values(iorbs))

    V_tens = problem.interaction.values

    n_tens = compute_n_tens(problem, ρ_tens)

    num_gridpoints = get_num_gridpoints(momentum_grid)

    length(ρ_tens.tensors) == num_gridpoints || throw(
        DimensionMismatch(
            "Density matrix has $(length(ρ_tens.tensors)) momentum blocks, " *
            "expected $num_gridpoints."
        )
    )

    # Total charge density summed over input momentum.
    density_sum = sum(n_tens) / num_gridpoints

    # Hartree interaction is orbital-independent, so the output is
    # proportional to the identity in orbital space.
    orbital_delta = mapreduce(iorb -> delta(iorb, prime(iorb)), *, orb_inds)

    result_tensors = Vector{ITensor}(undef, num_gridpoints)

    for ik in 1:num_gridpoints
        # Uniform momentum implies k1 = k3, so Hartree probes the
        # zero-momentum-transfer interaction element.
        V_entry = V_tens[ik, ik]

        result_tensors[ik] = (V_entry * density_sum) * orbital_delta
    end

    return FullTensor{N}(
        tensors = result_tensors
    )
end

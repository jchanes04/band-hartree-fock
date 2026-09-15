using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: CentralInteraction, AbstractInteraction

function construct_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    wavefunctions::Vector{ITensor},
    band_indices::Vector{Index{Int64}},
    mixings::Vector{Vector{Float64}}
) where {
    D,
    N,
    MG <: MomentumGrid,
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum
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

    length(band_indices) == nkr || throw(
        DimensionMismatch(
            "Expected $nkr band indices, " *
            "got $(length(band_indices))."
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
        ifold_p = prime(ifold)

        iband = band_indices[ikr]
        iband_p = prime(iband)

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

        F = ITensor(Float64, iband, iband_p)

        for n in eachval(iband)
            F[
                iband => n,
                iband_p => n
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
                (ifold_p, orb_inds_p..., iband_p)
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
    wavefunctions::ITensor,
    mixings::ITensor
) where {D, N, MG <: MomentumGrid, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    iband = uniqueind(mixings, momentum_indices)

    iorbs_p = map(prime, iorbs)
    iband_p = prime(iband)

    ρ = ITensor(momentum_indices..., iorbs..., iorbs_p...)

    for (ik_vals, _) in get_momentum_gridpoints(momentum_grid)
        U = wavefunctions * onehots(momentum_indices, ik_vals)

        mixing_mat = sum(
            mixings[
                [
                    ik => ik_val for (ik, ik_val) in zip(momentum_indices, ik_vals)
                ]...,
                iband => iband_val
            ] *
                onehot(iband => iband_val) *
                onehot(iband_p => iband_val)
            for iband_val in eachval(iband)
        )

        U_dag = conj(replaceinds(U, (iorbs..., iband), (iorbs_p..., iband_p)))

        ρ +=
            U * mixing_mat * U_dag *
            onehots(momentum_indices, ik_vals)
    end

    return ρ
end

function construct_folded_density_matrix_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_full::FullTensor{N}
) where {
    D,
    N,
    N_fold,
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs, momentum_grid = problem.settings

    folding_indices = get_folding_indices(problem)
    _, unfolding_map = get_folding_maps(problem)

    momentum_indices = get_momentum_indices(momentum_grid)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    nkr = length(folding_indices)

    ρ_folded_blocks = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]
        ifold_p = prime(ifold)

        ρk_folded = ITensor(
            ComplexF64,
            ifold,
            ifold_p,
            orb_inds...,
            orb_inds_p...
        )

        for fold_val in eachval(ifold)
            # Original FBZ gridpoint corresponding to this local
            # (RBZ point, fold) pair.
            ik_vals = unfolding_map[(ikr, fold_val)]

            # Extract the orbital density matrix at the original
            # full-BZ momentum.
            ρk = ρ_full.tensor * onehots(
                momentum_indices,
                ik_vals
            )

            # Translational invariance of the original density matrix
            # means it occupies only the diagonal folding sector
            # fold_val == fold_val.
            ρk_folded +=
                ρk *
                onehot(ifold => fold_val) *
                onehot(ifold_p => fold_val)
        end

        ρ_folded_blocks[ikr] = ρk_folded
    end

    println("Folded density matrix constructed!")

    return FullFoldedTensor(
        tensors = ρ_folded_blocks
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

    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    V_tens = problem.interaction.tensor

    nkr = length(folding_indices)
    result_tensors = Vector{ITensor}(undef, nkr)

    for ikr_out in 1:nkr
        ifold_out = folding_indices[ikr_out]

        F_out = ITensor(
            ComplexF64,
            ifold_out, ifold_out', orb_inds..., orb_inds_p...
        )

        for α1 in eachval(ifold_out),
            α3 in eachval(ifold_out)

            m1 = RBZ_fold_to_m[ikr_out][α1]
            m3 = RBZ_fold_to_m[ikr_out][α3]

            Δm13 = ntuple(
                i -> m1[i] - m3[i],
                N_fold
            )

            ik_vals_1 = unfolding_map[(ikr_out, α1)]

            F_13 = ITensor(ComplexF64, orb_inds..., orb_inds_p...)

            for ikr_src in 1:nkr
                ifold_src = folding_indices[ikr_src]

                ρ_src = ρ_tens.tensors[ikr_src]

                for α2 in eachval(ifold_src)
                    α4 = get_momentum_conserving_fold(
                        problem,
                        Δm13, ikr_src, α2
                    )

                    α4 === nothing && continue

                    ik_vals_4 = unfolding_map[(ikr_src, α4)]

                    V_entry = V_tens[
                        (
                            ik => ik_val
                            for (ik, ik_val) in
                            zip(momentum_indices, ik_vals_1)
                        )...,
                        (
                            ik => ik_val
                            for (ik, ik_val) in
                            zip(momentum_indices_p, ik_vals_4)
                        )...
                    ]

                    ρ_42 = ρ_src * onehots((ifold_src, ifold_src'), (α4, α2))

                    F_13 += V_entry * ρ_42
                end
            end

            F_out += F_13 * onehots((ifold_out, ifold_out'), (α1, α3))
        end

        result_tensors[ikr_out] = F_out
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

function compute_fock_tensor(
    problem::HFProblem{D, N, MG, P, HT, MS}, ρ_tens::ITensor
) where {
    D, N,
    MG <: MomentumGrid, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs, = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    V_tens = problem.interaction.tensor
    result = replaceinds(ρ_tens * V_tens, momentum_indices_p, momentum_indices)
    result ./= num_gridpoints

    return result
end

function compute_hartree_tensor(problem::HFProblem{D, N, MG, P, HT}, ρ_tens::ITensor) where
    {D, N, MG <: MomentumGrid, P, HT <: NoHartree}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
end

# Central potential implies Hartree term is diagonal in momentum
# and proportional to V(q = 0), which is zero under a neutral background
function compute_hartree_tensor(
    problem::HFProblem{D, N, MG, P, HT}, ρ_tens::ITensor
) where {
    D, N,
    MG <: MomentumGrid, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: NeutralizingBackground
}
    # Return empty tensor
    return ITensor(inds(ρ_tens)...)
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

    folding = problem.cache.momentum_folding
    folding === nothing && error(
        "Momentum folding has not been computed."
    )
    folding_indices = get_folding_indices(problem)
    RBZ_fold_to_m, _ = get_fold_offset_maps(problem)
    _, unfolding_map = get_folding_maps(problem)

    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    V_tens = problem.interaction.tensor

    n_tens = compute_n_tens(problem, ρ_tens)

    nkr = length(folding_indices)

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

            # --------------------------------------------------------
            # V(k1, k3)
            #
            # Unlike Fock, the Hartree potential depends only on the
            # two output momenta.
            # --------------------------------------------------------

            V_entry = V_tens[
                (
                    ik => ik_val
                    for (ik, ik_val) in
                    zip(momentum_indices, ik_vals_1)
                )...,
                (
                    ik => ik_val
                    for (ik, ik_val) in
                    zip(momentum_indices_p, ik_vals_3)
                )...
            ]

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

            H_out += (V_entry * density_sum) * orbital_delta *
                onehot(ifold_out => α1) * onehot(ifold_out_p => α3)
        end

        result_tensors[ikr_out] = H_out
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

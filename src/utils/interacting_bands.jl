using Parameters, ITensors
using ..BandHartreeFock

function diagonalize_folded_hamiltonian(
    problem::HFProblem{D, N, MG, P, HT, MS},
    tens::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings

    folding = problem.cache.momentum_folding
    folding === nothing && error(
        "Cannot diagonalize folded Hamiltonian: momentum folding has not been computed."
    )

    nkr = length(folding.RBZ_points)

    length(tens.tensors) == nkr || throw(
        DimensionMismatch(
            "Folded tensor contains $(length(tens.tensors)) RBZ blocks, " *
            "but momentum folding contains $nkr RBZ points."
        )
    )

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    norb_states = prod(dim(i) for i in orb_inds)

    # Ragged results: the number of states can vary with ikr.
    result_energies = Vector{Vector{Float64}}(undef, nkr)
    result_wavefunctions = Vector{ITensor}(undef, nkr)
    result_band_indices = Vector{Index{Int64}}(undef, nkr)

    for ikr in 1:nkr
        Hk = tens.tensors[ikr]

        # This is the LOCAL folding index for this RBZ point.
        ifold = folding.folding_indices[ikr]
        ifold_p = prime(ifold)

        nstates = dim(ifold) * norb_states

        # Optional but useful while migrating the code.
        @assert ifold in inds(Hk)
        @assert ifold_p in inds(Hk)

        for iorb in orb_inds
            @assert iorb in inds(Hk)
            @assert prime(iorb) in inds(Hk)
        end

        # ------------------------------------------------------------
        # Diagonalize this local RBZ block directly.
        # ------------------------------------------------------------

        Dk, Uk = eigen(
            Hk,
            (ifold, orb_inds...),
            (ifold_p, orb_inds_p...);
            ishermitian = true
        )

        # Dk has diagonal storage. Extracting the store directly avoids
        # turning it into a dense matrix.
        Ek = Float64.(real.(store(Dk).data))

        length(Ek) == nstates || throw(
            DimensionMismatch(
                "Diagonalization at RBZ point $ikr returned $(length(Ek)) " *
                "eigenvalues, expected $nstates."
            )
        )

        # ------------------------------------------------------------
        # Sort eigenvalues and reorder eigenvectors identically.
        # ------------------------------------------------------------

        permutation = sortperm(Ek)

        Ek_sorted = Ek[permutation]

        # Eigenvector index created internally by eigen().
        iband_unsorted = commonind(Dk, Uk)

        iband = Index(nstates, "band,kr=$ikr")

        # R maps:
        #
        #     sorted band new_idx
        #         -> unsorted eigenvector permutation[new_idx]
        #
        # Contracting Uk * R therefore permutes the eigenvector columns
        # into the same order as Ek_sorted.
        R = ITensor(iband_unsorted, iband)

        for (new_idx, old_idx) in enumerate(permutation)
            R[
                iband_unsorted => old_idx,
                iband => new_idx
            ] = 1.0
        end

        Uk_sorted = Uk * R

        # eigen() returns eigenvectors on the right/primed physical indices.
        # Convert to our convention:
        #
        #     U[ifold, orb..., band]
        #
        Uk_reindexed = replaceinds(
            Uk_sorted,
            (ifold_p, orb_inds_p...),
            (ifold, orb_inds...)
        )

        result_energies[ikr] = Ek_sorted
        result_wavefunctions[ikr] = Uk_reindexed
        result_band_indices[ikr] = iband
    end

    return (
        energies = result_energies,
        wavefunctions = result_wavefunctions,
        band_indices = result_band_indices
    )
end
using Parameters, ITensors
using ..BandHartreeFock

function diagonalize_folded_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack momentum_grid, iorbs = problem.settings

    ikr, ifold = get_folding_indices(problem)

    ifold_p = prime(ifold)
    iorbs_p = map(prime, iorbs)

    # Number of states in each k_red block
    nstates = dim(ifold) * mapreduce(dim, *, values(iorbs))

    iband = Index(nstates, "band")
    iband_unsorted = Index(nstates, "band_unsorted")

    rebanded_energies = ITensor(Float64, ikr, iband)
    rebanded_wavefunctions = ITensor(
        ComplexF64,
        ikr,
        ifold,
        iorbs...,
        iband
    )

    for ikr_val in eachval(ikr)

        # Extract the (fold, fold', orb, orb') block
        # corresponding to this reduced momentum.
        H_block = H * onehot(ikr => ikr_val)

        # Diagonalize in the combined (fold, orb) space.
        D, P = eigen(
            H_block,
            (ifold, iorbs...),
            (ifold_p, iorbs_p...);
            ishermitian = true
        )

        iband_at_kr = commonind(D, P)

        # Eigenvalues
        D_unsorted = ITensor(store(D).data, iband_unsorted)

        # Eigenvectors
        P_unsorted = replaceinds(P, iband_at_kr => iband_unsorted)

        permutation_positions = sortperm(real.(store(D).data))
        permutation_tens = permutation_tensor(iband_unsorted, iband, permutation_positions)

        # Put this k_red block into the output.
        rebanded_energies += D_unsorted * permutation_tens * onehot(ikr => ikr_val)

        P_sorted = swapinds(
            P_unsorted * permutation_tens,
            (iorbs_p..., ifold_p),
            (iorbs..., ifold)
        )
        rebanded_wavefunctions += P_sorted * onehot(ikr => ikr_val)
    end

    return real(rebanded_energies), rebanded_wavefunctions
end
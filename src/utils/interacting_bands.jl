using Parameters, ITensors
using ..BandHartreeFock

function diagonalize_unfolded_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    folding_tens = get_folding_tensor(problem)
    ikr, ifold = get_folding_indices(problem)

    momentum_indices_p = map(prime, momentum_indices)
    iorbs_p = map(prime, iorbs)

    # ishermitian is not well documented and isn't totally implemented
    # return to change if causes problems in the future
    D, P = eigen(
        H,
        (momentum_indices..., iorbs...,),
        (momentum_indices_p..., iorbs_p...,);
        ishermitian = true
    )
    ilink = commonind(D, P)

    # Insert this k's data into the big tensors
    one_index_D = ITensor(store(D).data, ilink)

    eigenwavefunctions = replaceinds(P, (momentum_indices_p..., iorbs_p...), (momentum_indices..., iorbs...))
    folded_wavefunctions = eigenwavefunctions * folding_tens

    # We need to assign each eigenvector and eigenvalue to the
    # kr block where the eigenvector lies most inside
    norm2_tens = real.(abs2.(folded_wavefunctions))
    ones_block = ITensor(Float64, ifold, iorbs...)
    fill!(ones_block, 1.0)
    block_norm2_tens = norm2_tens * ones_block
    block_norm_tens = real(sqrt.(block_norm2_tens))
    block_norm_array = Array(block_norm_tens, ikr, ilink)

    link_kr_assignments = [Int[] for _ in eachval(ikr)]

    for link_val in eachval(ilink)
        ikr_val = argmax(block_norm_array[:, link_val])
        push!(link_kr_assignments[ikr_val], link_val)
    end

    new_band_max = maximum(length.(link_kr_assignments))
    if new_band_max > dim(ifold) * mapreduce(dim, *, values(iorbs))
        throw(ErrorException("Invalid band assignment, likely caused by nonorthogonal wavefunctions"))
    end

    iband = Index(new_band_max, "band")

    energy_band_combiner = ITensor(ikr, ilink, iband)
    wavefunction_band_combiner = ITensor(ilink, iband)

    for (ikr_val, link_list) in enumerate(link_kr_assignments)
        for (b, link_val) in enumerate(link_list)
            energy_band_combiner[
                ikr => ikr_val,
                ilink => link_val,
                iband => b
            ] = 1.0
            wavefunction_band_combiner[
                ilink => link_val,
                iband => b
            ] = 1.0
        end
    end

    rebanded_wavefunctions = folded_wavefunctions * wavefunction_band_combiner
    rebanded_energies = real(one_index_D * energy_band_combiner)

    return rebanded_energies, rebanded_wavefunctions
end
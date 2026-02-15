using Parameters, ITensors
using ..BandHartreeFock

# TODO: implement gauge fixing
function diagonalize_unfolded_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    folding_tens = get_folding_tensor(problem)
    ikr, ifold = get_folding_indices(problem)

    momentum_indices_p = map(prime, momentum_indices)
    iorbs_p = map(prime, iorbs)

    D, P = eigen(H, (momentum_indices..., iorbs...,), (momentum_indices_p..., iorbs_p...,))
    ilink = commonind(D, P)

    # Insert this k's data into the big tensors
    one_index_D = ITensor(store(D).data, ilink)

    eigenwavefunctions = replaceinds(P, (momentum_indices_p..., iorbs_p...), (momentum_indices..., iorbs...))
    folded_wavefunctions = eigenwavefunctions * folding_tens

    norm2_tens = real.(abs.(folded_wavefunctions))
    ones_block = ITensor(Float64, ifold, iorbs...)
    fill!(ones_block, 1.0)
    block_norm2_tens = norm2_tens * ones_block
    block_norm_tens = sqrt.(block_norm2_tens)

    block_norm_array = real.(Array(block_norm_tens, ikr, ilink))
    bands_per_k = Vector{Vector{Int}}(undef, dim(ikr))
    tol = 1e-8

    for ikr_val in eachval(ikr)
        bands_per_k[ikr_val] = findall(link_val -> block_norm_array[ikr_val, link_val] > tol, eachval(ilink))
    end

    band_to_k_new = Dict{Int, Tuple{Int, Int}}()

    for ikr_val in eachval(ikr)
        for (newb, link) in enumerate(bands_per_k[ikr_val])
            band_to_k_new[link] = (ikr_val, newb)
        end
    end
    new_band_max = maximum(length.(bands_per_k))
    iband = Index(new_band_max, "band")

    energy_band_combiner = ITensor(ikr, ilink, iband)
    wavefunction_band_combiner = ITensor(ilink, iband)

    for (link_val, (ikr_val, b)) in band_to_k_new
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

    

    rebanded_wavefunctions = folded_wavefunctions * wavefunction_band_combiner
    rebanded_energies = real(one_index_D * energy_band_combiner)

    return rebanded_energies, rebanded_wavefunctions
end
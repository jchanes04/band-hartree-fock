using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem

function compute_noninteracting_spectrum_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    
    iorbs_p = map(prime, iorbs)

    H_at_k = problem.hamiltonian * onehots(momentum_indices, ik_vals)
	D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
    # D and P are indexed by a "compound index" λ formed by the right indices
	iλ = commonind(D, P)
    spectrum = [real(D[iλ => n, iλ' => n]) for n in eachval(iλ)]
    sort!(spectrum)

    return spectrum
end

function compute_noninteracting_state_at_k(problem::HFProblem{D, N}, ik_vals::NTuple{N, Int}) where {D, N}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    
    iorbs_p = map(prime, iorbs)

    H_at_k = problem.hamiltonian * onehots(momentum_indices, ik_vals)
	eigv_tens, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
    # D and P are indexed by a "compound index" λ formed by the right indices
	iλ = commonind(eigv_tens, P)
    Nband = dim(iλ)
    spectrum = [real(eigv_tens[iλ => n, iλ' => n]) for n in eachval(iλ)]

    iband = Index(Nband, "band")
    permutation_positions = sortperm(spectrum)
    permutation_tens = permutation_tensor(iλ, iband, permutation_positions)

    unsorted_wv = swapinds(P, (iorbs_p...,), (iorbs...,))
    sorted_wv = unsorted_wv * permutation_tens

    return sorted_wv
end

function get_noninteracting_spectrum_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    spectrum = memoize_dict!(problem.cache, :noninteracting_spectrum_at_k, ik_vals) do
        spectrum = compute_noninteracting_spectrum_at_k(problem, ik_vals)
        return spectrum
    end
    return spectrum
end

function get_noninteracting_state_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    state = memoize_dict!(problem.cache, :noninteracting_state_at_k, ik_vals) do
        state = compute_noninteracting_state_at_k(problem, ik_vals)
        return state
    end
    return state
end

function diagonalize_hamiltonian(
    problem::HFProblem{D, N},
    H::FullTensor{N}
) where {D, N}
    @unpack iorbs = problem.settings

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    nk = length(H.tensors)

    energies = Vector{Vector{Float64}}(undef, nk)
    wavefunctions = Vector{ITensor}(undef, nk)

    # Uniform momentum blocks all have the same Hilbert-space dimension.
    Nband = prod(dim, orb_inds)

    # Use the same band index for every momentum block.
    iband = Index(Nband, "band")
    iband_unsorted = Index(Nband, "band_unsorted")

    for ik in eachindex(H.tensors)
        H_at_k = H.tensors[ik]

        # Diagonalize this momentum block.
        D_tens, P = eigen(
            H_at_k,
            orb_inds,
            orb_inds_p
        )

        iband_at_k = commonind(D_tens, P)

        # Extract and sort eigenvalues.
        E_unsorted = real.(store(D_tens).data)
        permutation_positions = sortperm(E_unsorted)

        energies[ik] = E_unsorted[permutation_positions]

        # Replace the local band index from eigen() with a common
        # temporary index, then sort into the global band index.
        P_unsorted = replaceinds(
            P,
            iband_at_k => iband_unsorted
        )

        permutation_tens = permutation_tensor(
            iband_unsorted,
            iband,
            permutation_positions
        )

        P_sorted = P_unsorted * permutation_tens

        # Convert the orbital output indices back to the unprimed
        # orbital indices used by the wavefunction convention.
        wavefunctions[ik] = swapinds(
            P_sorted,
            orb_inds_p,
            orb_inds
        )
    end

    return energies, wavefunctions
end

function get_noninteracting_bands(problem::HFProblem)
    fetched_bands = memoize_field!(problem.cache, :noninteracting_bands) do
        bands = diagonalize_hamiltonian(problem, problem.hamiltonian)
        return bands
    end
    return fetched_bands
end

function get_noninteracting_state(
    problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs = problem.settings

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ0 === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    energies, eigenwavefunctions = memoize_field!(problem.cache, :noninteracting_bands) do
        bands = diagonalize_hamiltonian(problem, problem.hamiltonian)
        return bands
    end

    T = something(temperature, 0.001)

    μ = if filling_frac === nothing
        μ0
    else
        states_per_k = prod(dim, values(iorbs))
        num_gridpoints = get_num_gridpoints(momentum_grid)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(Ek -> map(E -> n_F(E, μ, T), Ek), energies)

    ρ_tens = construct_density_matrix_tensor(
        problem,
        eigenwavefunctions,
        mixings
    )

    return ρ_tens
end

function get_noninteracting_state(
    problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ0 === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    energies, eigenwavefunctions = memoize_field!(problem.cache, :noninteracting_bands) do
        folded_hamiltonian = fold_full_tensor(
            problem,
            problem.hamiltonian
        )

        bands = diagonalize_folded_hamiltonian(
            problem,
            folded_hamiltonian
        )

        return (bands.energies, bands.wavefunctions)
    end

    T = something(temperature, 0.001)

    μ = if filling_frac === nothing
        μ0
    else
        states_per_k = prod(dim, values(iorbs))
        num_gridpoints = get_num_gridpoints(momentum_grid)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(Ekr -> map(E -> n_F(E, μ, T), Ekr), energies)

    ρ_tens = construct_density_matrix_tensor(
        problem,
        eigenwavefunctions,
        mixings
    )

    return ρ_tens
end

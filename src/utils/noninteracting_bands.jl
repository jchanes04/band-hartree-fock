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

function diagonalize_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    iorbs_p = map(prime, iorbs)

    # Diagonalize first k-point to determine dimensions
    H_first_k = H * onehots(momentum_indices, Tuple(1 for _ in momentum_indices))
    D1, P1 = eigen(H_first_k, (iorbs..., ), (iorbs_p..., ))
    iband1 = commonind(D1, P1)
    Nband = dim(iband1)

    iband = Index(Nband, "band")
    iband_unsorted = Index(Nband, "band_unsorted")

    # Preallocate results
    energies = ITensor(ComplexF64, momentum_indices..., iband)
    eigenwavefunctions = ITensor(ComplexF64, momentum_indices..., iorbs..., iband)

    for ik_vals in Iterators.product(map(eachval, momentum_indices)...)
        # Select H(k)
        H_at_k = H * onehots(momentum_indices, ik_vals)

        # Diagonalize at this k
        D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
        iband_at_k = commonind(D, P)

        # Replace the local iband_at_k with the global iband
        P_unsorted = replaceinds(P, iband_at_k => iband_unsorted)

        # Insert this k's data into the big tensors
        D_unsorted = ITensor(store(D).data, iband_unsorted)
        permutation_positions = sortperm(real.(store(D).data))
        permutation_tens = permutation_tensor(iband_unsorted, iband, permutation_positions)

        energies += D_unsorted * permutation_tens * onehots(momentum_indices, ik_vals)
        P_sorted = P_unsorted * permutation_tens
        eigenwavefunctions += swapinds(P_sorted, iorbs_p, iorbs) * onehots(momentum_indices, ik_vals)
    end

    return real(energies), eigenwavefunctions
end

function get_noninteracting_bands(problem::HFProblem)
    bands = memoize_field!(problem.cache, :noninteracting_bands) do
        bands = diagonalize_hamiltonian(problem, problem.hamiltonian)
        return bands
    end
    return bands
end

function get_noninteracting_state(
    problem::HFProblem;
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
)
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ0 === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    energies, eigenwavefunctions = memoize_field!(problem.cache, :noninteracting_bands) do
        bands = diagonalize_hamiltonian(problem, problem.hamiltonian)
        return bands
    end

    if temperature === nothing
        T = 0.001
    else
        T = temperature
    end

    if filling_frac === nothing
        μ = μ0
    else
        states_per_k = prod(dim, values(iorbs))
        num_gridpoints = mapreduce(dim, *, momentum_indices)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        μ = find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(x -> n_F(x, μ, T), energies)

    ρ_tens = construct_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_tens
end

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

function get_noninteracting_spectrum_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    spectrum = memoize_dict!(problem.cache, :noninteracting_spectrum_at_k, ik_vals) do
        spectrum = compute_noninteracting_spectrum_at_k(problem, ik_vals)
        return spectrum
    end
    return spectrum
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
        P_global = replaceinds(P, iband_at_k => iband)

        # Insert this k's data into the big tensors
        one_index_D = ITensor(store(D).data, iband)
        energies += one_index_D * onehots(momentum_indices, ik_vals)
        eigenwavefunctions += swapinds(P_global, iorbs_p, iorbs) * onehots(momentum_indices, ik_vals)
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

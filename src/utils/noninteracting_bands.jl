using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem

function compute_noninteracting_spectrum_at_k(problem::HFProblem, ikμ1_val, ikμ2_val, ikμ3_val)
    @unpack momentum_indices, iorbs = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices
    
    iorbs_p = map(prime, iorbs)

    H_at_k = problem.hamiltonian *
        onehot(ikμ1=>ikμ1_val) *
        onehot(ikμ2=>ikμ2_val) *
        onehot(ikμ3=>ikμ3_val)
	D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
    # D and P are indexed by a "compound index" λ formed by the right indices
	iλ = commonind(D, P)
    spectrum = [real(D[iλ => n, iλ' => n]) for n in eachval(iλ)]
    sort!(spectrum)

    return spectrum
end

function get_noninteracting_spectrum_at_k(problem::HFProblem, ikμ1_val, ikμ2_val, ikμ3_val)
    spectrum = memoize_dict!(problem.cache, :noninteracting_spectrum_at_k, (ikμ1_val, ikμ2_val, ikμ3_val)) do
        spectrum = compute_noninteracting_spectrum_at_k(problem, ikμ1_val, ikμ2_val, ikμ3_val)
        return spectrum
    end
    return spectrum
end

function diagonalize_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack momentum_indices, iorbs = problem.settings
    ikμ1, ikμ2, ikμ3 = momentum_indices

    iorbs_p = map(prime, iorbs)

    # Diagonalize first k-point to determine dimensions
    H_first_k = H * onehot(ikμ1=>1) * onehot(ikμ2=>1) * onehot(ikμ3=>1)
    D1, P1 = eigen(H_first_k, (iorbs..., ), (iorbs_p..., ))
    iband1 = commonind(D1, P1)
    Nband = dim(iband1)

    iband = Index(Nband, "band")

    # Preallocate results
    energies = ITensor(ComplexF64, ikμ1, ikμ2, ikμ3, iband)
    eigenwavefunctions = ITensor(ComplexF64, ikμ1, ikμ2, ikμ3, iorbs..., iband)

    for ikμ1_val in eachval(ikμ1), ikμ2_val in eachval(ikμ2), ikμ3_val in eachval(ikμ3)
        # Select H(k)
        H_at_k = H * onehot(ikμ1=>ikμ1_val) * onehot(ikμ2=>ikμ2_val) * onehot(ikμ3=>ikμ3_val)

        # Diagonalize at this k
        D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
        iband_at_k = commonind(D, P)

        # Replace the local iband_at_k with the global iband
        P_global = replaceinds(P, iband_at_k => iband)

        # Insert this k's data into the big tensors
        one_index_D = ITensor(store(D).data, iband)
        energies += one_index_D * onehot(ikμ1=>ikμ1_val) * onehot(ikμ2=>ikμ2_val) * onehot(ikμ3=>ikμ3_val)
        eigenwavefunctions += swapinds(P_global, iorbs_p, iorbs) *
            onehot(ikμ1=>ikμ1_val) *
            onehot(ikμ2=>ikμ2_val) *
            onehot(ikμ3=>ikμ3_val)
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

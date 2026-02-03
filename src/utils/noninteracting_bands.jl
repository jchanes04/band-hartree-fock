using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem

function compute_noninteracting_spectrum_at_k(problem::HFProblem, ikx_val, iky_val, ikz_val)
    @unpack ikx, iky, ikz, iorbs = problem.settings
    
    iorbs_p = map(prime, iorbs)

    H_at_k = problem.hamiltonian *
        onehot(ikx=>ikx_val) *
        onehot(iky=>iky_val) *
        onehot(ikz=>ikz_val)
	D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
    # D and P are indexed by a "compound index" λ formed by the right indices
	iλ = commonind(D, P)
    spectrum = [real(D[iλ => n, iλ' => n]) for n in eachval(iλ)]
    sort!(spectrum)

    return spectrum
end

function get_noninteracting_spectrum_at_k(problem::HFProblem, ikx_val, iky_val, ikz_val)
    spectrum = memoize_dict!(problem.cache, :noninteracting_spectrum_at_k, (ikx_val, iky_val, ikz_val)) do
        spectrum = compute_noninteracting_spectrum_at_k(problem, ikx_val, iky_val, ikz_val)
        return spectrum
    end
    return spectrum
end

# TODO: implement gauge fixing
function diagonalize_hamiltonian(problem::HFProblem, H::ITensor)
    @unpack ikx, iky, ikz, iorbs = problem.settings

    iorbs_p = map(prime, iorbs)

    # Diagonalize first k-point to determine dimensions
    H_first_k = H * onehot(ikx=>1) * onehot(iky=>1) * onehot(ikz=>1)
    D1, P1 = eigen(H_first_k, (iorbs..., ), (iorbs_p..., ))
    iband1 = commonind(D1, P1)
    Nband = dim(iband1)

    iband = Index(Nband, "band")

    # Preallocate results
    energies = ITensor(ComplexF64, ikx, iky, ikz, iband)
    eigenwavefunctions = ITensor(ComplexF64, ikx, iky, ikz, iorbs..., iband)

    for ikx_val in eachval(ikx), iky_val in eachval(iky), ikz_val in eachval(ikz)
        # Select H(k)
        H_at_k = H * onehot(ikx=>ikx_val) * onehot(iky=>iky_val) * onehot(ikz=>ikz_val)

        # Diagonalize at this k
        D, P = eigen(H_at_k, (iorbs...,), (iorbs_p...,))
        iband_at_k = commonind(D, P)

        # Replace the local iband_at_k with the global iband
        P_global = replaceinds(P, iband_at_k => iband)

        # Insert this k's data into the big tensors
        one_index_D = ITensor(store(D).data, iband)
        energies += one_index_D * onehot(ikx=>ikx_val) * onehot(iky=>iky_val) * onehot(ikz=>ikz_val)
        eigenwavefunctions += swapinds(P_global, iorbs_p, iorbs) *
            onehot(ikx=>ikx_val) *
            onehot(iky=>iky_val) *
            onehot(ikz=>ikz_val)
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

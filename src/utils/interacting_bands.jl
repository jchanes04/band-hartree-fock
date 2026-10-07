using Parameters, ITensors
using ..BandHartreeFock

# Diagonalize folded Hermitian blocks with sorted energies and local band indices.
function diagonalize_folded_hamiltonian(
    problem::HFProblem{D,N,MG,P,HT,MS}, H::FullFoldedTensor
) where {D,N,MG,P,HT,MS<:FoldedMomentum}
    folding_indices = get_folding_indices(problem)
    length(H.tensors) == length(folding_indices) || throw(DimensionMismatch("Hamiltonian/RBZ block counts differ."))
    iorbs = Tuple(values(problem.settings.iorbs))
    orbital_dim = prod(dim, iorbs)
    energies = Vector{Vector{Float64}}(undef, length(folding_indices))
    wavefunctions = Vector{ITensor}(undef, length(folding_indices))
    bands = Vector{Index{Int64}}(undef, length(folding_indices))
    for (kr_idx, ifold) in enumerate(folding_indices)
        bands[kr_idx] = Index(dim(ifold) * orbital_dim, "band,kr=$kr_idx")
        energies[kr_idx], wavefunctions[kr_idx] = _diagonalize_operator_block(H.tensors[kr_idx], (ifold,iorbs...), bands[kr_idx])
    end
    return (energies=energies, wavefunctions=wavefunctions, band_indices=bands)
end

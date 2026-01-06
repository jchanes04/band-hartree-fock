module Utils

using ..BandHartreeFock
using ..BandHartreeFock: ProblemSettings, NoHartree, NeutralizingBackground, FullHartree, AbstractPotential

include("interface.jl")

include("misc.jl")
include("noninteracting_bands.jl")
include("tensor_construction.jl")

export get_noninteracting_spectrum_at_k,
    diagonalize_hamiltonian,
    get_noninteracting_bands,
    n_F,
    expected_filling,
    find_μ,
    onehots,
    construct_central_potential,
    construct_density_matrix_tensor,
    compute_fock_tensor,
    compute_hartree_tensor

end # module
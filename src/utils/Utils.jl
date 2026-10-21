module Utils

using ..BandHartreeFock
using ..BandHartreeFock: ProblemSettings,
    NoHartree,
    NoInteraction,
    NeutralizingBackground,
    FullHartree,
    AbstractInteraction,
    ParallelogramGrid,
    TriangularGrid,
    HartreeTreatment,
    MomentumFolding,
    UniformMomentum,
    FoldedMomentum,
    HFProblem,
    FullTensor,
    FullFoldedTensor,
    AbstractFullTensor,
    CentralInteraction,
    MomentumConservingInteraction,
    OrbitalInteraction,
    RealMomentumInteraction,
    ContinuumDomain,
    LatticeBZ,
    MomentumGrid,
    MomentumDomain

include("interface.jl")

include("tensor_operations.jl")
include("misc.jl")
include("folding.jl")
include("grid_construction.jl")
include("gridding.jl")
include("noninteracting_bands.jl")
include("interacting_bands.jl")
include("interaction_construction.jl")
include("interaction_workspace.jl")
include("tensor_construction.jl")
include("orbital_interaction.jl")
include("reference_density.jl")
include("initialization.jl")
include("symmetry.jl")
include("exporting.jl")

export get_noninteracting_spectrum_at_k,
    diagonalize_hamiltonian,
    diagonalize_unfolded_hamiltonian,
    get_noninteracting_bands,
    get_noninteracting_state_at_k,
    n_F,
    expected_filling,
    find_μ,
    onehots,
    add_fold_coherence,
    build_full_tensor,
    construct_central_interaction,
    construct_density_matrix_tensor,
    construct_folded_ρ0,
    construct_momentum_conserving_interaction,
    compute_fock_tensor,
    compute_hartree_tensor,
    construct_parallelogram_grid,
    construct_triangular_grid,
    create_C3_grid_rotation,
    create_C3_projection,
    create_C6_grid_rotation,
    create_C6_projection,
    dag_full_tensor,
    diagonalize_folded_hamiltonian,
    filled_band_reference,
    fold_full_tensor,
    get_RBZ,
    get_RBZ_points,
    get_canonical_folding,
    get_folding_indices,
    get_folding_maps,
    get_fold_offset_maps,
    get_momentum_gridpoints,
    get_noninteracting_state,
    get_num_gridpoints,
    get_momentum_weight,
    get_grid_basis,
    get_triangular_neighbor_indices,
    get_grid_triangles,
    interpolate_triangular_grid,
    multiply_full_tensors,
    permutation_tensor,
    real_inner,
    trace_full_tensor,
    wrap_to_BZ

end # module

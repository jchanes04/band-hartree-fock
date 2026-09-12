function compute_noninteracting_spectrum_at_k end
function get_noninteracting_spectrum_at_k end
function diagonalize_hamiltonian end
function n_F end
function expected_filling end
function find_μ end
function onehots end

"""
    construct_central_interaction(ft_potential::Function, settings::ProblemSettings)

Construct an instance of [`CentralInteraction`](@ref) using the specified Fourier-transformed potential.

The potential function passed in to this function should take a single argument (the momentum difference)
and return the value of the potential for any two momentum points with that momentum difference magnitude.
For example, the 3-dimensional Coulomb potential could be defined by passing:
```julia
ft_potential(q) -> C / q^2
```
"""
function construct_central_interaction end

"""
    construct_parallelogram_grid(domain::MomentumDomain, num_points::NTuple{D, Int})
    construct_parallelogram_grid(domain::MomentumDomain, num_points::NTuple{D, Int}; [k_rads::NTuple{D, Float64}], [grid_basis::NTuple{D, SVector{D, Float64}}])

Construct an instance of [`ParallelogramGrid`](@ref) with the given settings.

If `domain` is a `LatticeBZ`, then the default behavior is to use a parallelogram grid with axes parallel to the reciprocal lattice vectors that spans the entire FBZ. `grid_basis` specifies the reciprocal lattice vectors used as a basis for the generated grid. `k_rads` specifies the distances along each of the grid axes that the axis spans in ``k`` space. If both `grid_basis` and `k_rads` are specified, then the directions of `grid_basis` are used and the magnitudes are normalized to satisfy `k_rads`.

In the default `LatticeBZ` behavior, only one of two opposite "edges" of the grid are populated with points, since the FBZ forms a torus topologically and two opposite edges are really the same set of points. In all other cases, this condition is not assumed to be satisfied and all edges are populated with gridpoints.
"""
function construct_parallelogram_grid end

"""
    construct_triangular_grid(domain::MD, num_layers::Int, k_spacing::Float64)

Construct an instance of [`TriangularGrid`](@ref) with the given settings.

The shape of the grid naturally forms "layers", each of which is shaped like a hexagon. Currently, the only possible alignment is to have one pair of the sides of these hexagons parallel to the ``k_x`` axis (with ``k_x`` as the first entry of ``k``). The momentum domain is not currently used in the grid computation.

Note that despite representing 2-dimensional ``k`` points, the triangular grid only stores one momentum index internally. This is due to lack of ITensors support for ragged tensors and resulting speedups in computation time.
"""
function construct_triangular_grid end

"""
    get_momentum_indices(momentum_grid::MomentumGrid)

Get the momentum grid indices for the given momentum grid.

Returns an iterable with `Index` entries. Note that different grid choices may return different numbers of momentum indices.
"""
function get_momentum_indices end

"""
    get_momentum_gridpoints(momentum_grid::MomentumGrid)

Get an iterable of momentum index values and ``k`` values over the entire momentum grid.

Returns an iterable with entries of the form `(ik_vals, k)` where `ik_vals` is a tuple of index values for the momentum grid indices and `k` is an `SVector` with the value of ``k`` in the FBZ.
"""
function get_momentum_gridpoints end

"""
    create_C3_grid_rotation(problem::HFProblem{D, N, MG})

Creates a function which rotates a tensor represented using a `TriangularGrid` by an angle of ``2π/3``. 

This function only acts to rotate the momentum grid. Typically, the grid rotation caused by spatial rotations is accompanied by a unitary action on the basis states, which this function does not capture. 

Returns a function of the form `rotate(tens::ITensor)`. The input `tens` must be a tensor with full indices represented on the same triangular momentum grid that is defined in `problem`.
"""
function create_C3_grid_rotation end

"""
    create_C6_grid_rotation(problem::HFProblem{D, N, MG})

Creates a function which rotates a tensor represented using a `TriangularGrid` by an angle of ``π/3``. 
    
This function only acts to rotate the momentum grid. Typically, the grid rotation caused by spatial rotations is accompanied by a unitary action on the basis states, which this function does not capture.

Returns a function of the form `rotate(tens::ITensor)`. The input `tens` must be a tensor with full indices represented on the same triangular momentum grid that is defined in `problem`.
"""
function create_C6_grid_rotation end

"""
    create_C3_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor)

Creates a function which projects a given state onto the subspace of threefold rotationally symmetric states.
    
This function takes into account the rotation of the momentum grid as well as the unitary operator applied to the basis states through `orbital_operator`. 

Returns a function of the form `project(tens::ITensor)`. The input `tens` must be a tensor with full indices represented on the same triangular momentum grid that is defined in `problem`.
"""
function create_C3_projection end

"""
    create_C6_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor)

Creates a function which projects a given state onto the subspace of sixfold rotationally symmetric states.
    
This function takes into account the rotation of the momentum grid as well as the unitary operator applied to the basis states through `orbital_operator`. 

Returns a function of the form `project(tens::ITensor)`. The input `tens` must be a tensor with full indices represented on the same triangular momentum grid that is defined in `problem`.
"""
function create_C6_projection end

"""
    dag_full_tensor(settings::ProblemSettings, T::ITensor)

Computes the Hermitian conjugate of a tensor with full indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full tensors are assumed to be block-diagonal in momentum, the momentum indices are left unchanged, primed/unprimed orbital indices are swapped, and a complex conjugate is applied.

Returns another `ITensor` with full indices.
"""
function dag_full_tensor end

"""
    dag_full_folded_tensor(settings::ProblemSettings, ifold::Index, T::ITensor)

Computes the Hermitian conjugate of a tensor with full-folded indices.

The `settings` and `ifold` parameters are used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full-folded tensors are assumed to be block-diagonal in reduced momentum, the reduced momentum indices are left unchanged, primed/unprimed orbital indices are swapped, and a complex conjugate is applied.

Returns another `ITensor` with full-folded indices.
"""
function dag_full_folded_tensor end

"""
    multiply_full_tensors(settings::ProblemSettings, T1::ITensor, T2::ITensor)

Computes the matrix product ``T_1 T_2`` of two tensors with full indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital/folding indices. Since full tensors are assumed to be block-diagonal in momentum, corresponding momentum blocks in the two tensors are multiplied together as matrices. The unprimed orbital indices of the tensors are treated as row indices and the primed indices are treated as column indices. 

Returns another `ITensor` with full indices.
"""
function multiply_full_tensors end

"""
    multiply_full_folded_tensors(problem::HFProblem, T1::ITensor, T2::ITensor)

Computes the matrix product ``T_1 T_2`` of two tensors with full-folded indices.

The problem settings and folding configuration in the `probelm` parameter are used to identify which indices of the tensor are momentum indices and which are orbital/folding indices. Since full-folded tensors are assumed to be block-diagonal in reduced momentum, corresponding reduced momentum blocks in the two tensors are multiplied together as matrices. The unprimed orbital indices of the tensors are treated as row indices and the primed indices are treated as column indices. 

Returns another `ITensor` with full-folded indices.
"""
function multiply_full_folded_tensors end

"""
    trace_full_tensor(settings::ProblemSettings, T::ITensor)

Computes the trace of a tensor with full indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full tensors are assumed to be block-diagonal in momentum, the trace is summed across all momentum indices, and only elements with identical primed and unprimed orbital index values are summed.
"""
function trace_full_tensor end

"""
    trace_full_folded_tensor(settings::ProblemSettings, ifold::Index, T::ITensor)

Computes the trace of a tensor with full-folded indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full tensors are assumed to be block-diagonal in momentum, the trace is summed across all momentum indices, and only elements with identical primed and unprimed orbital index values are summed.
"""
function trace_full_folded_tensor end

"""
    get_noninteracting_bands(problem::HFProblem)

Fetches the energy spectrum and eigenstates of the noninteracting Hamiltonian of the given `problem`.

The result from the problem cache is returned if it exists, otherwise the Hamiltonian is diagonalized to obtain the result.

Returns a tuple with first entry `energies::ITensor` containing the energy spectrum and second entry `eigenstates::ITensor` containing the eigenstates of the tensors. Both tensors share a common index `iband` which is ordered in increasing energy, but cases with degenerate energies may have unstable ordering between degenerate states.

# `energies` Indices
The `energies` tensor has an `iband` index and all momentum indices.

# `eigenstates` Indices
The `eigenstates` tensor has an `iband` index, all momentum indices, and all orbital indices.
"""
function get_noninteracting_bands end

"""
    get_noninteracting_state(problem::HFProblem; [filling_frac::Real], [μ0::Real], [temperature::Real])

Fetches the noninteracting ground state `ρ` corresponding to a given filling or chemical potential.

Exactly one of `filling_frac`, `μ0` should be specified. The temperature parameter is used to partially occupy eigenstates which are very close to the chemical potential, which is especially recommended for stability in metallic systems.

Returns the noninteracting ground state `ρ` as an ITensor with full indices.
"""
function get_noninteracting_state end

"""
    interpolate_triangular_grid(momentum_grid::TriangularGrid, values::AbstractVector, target::SVector{2,<:Real})

Interpolates a value onto a target point using its values at vertices of a triangular grid.
"""
function interpolate_triangular_grid end
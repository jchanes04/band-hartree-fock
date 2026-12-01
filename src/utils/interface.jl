function compute_noninteracting_spectrum_at_k end
"""
    get_noninteracting_spectrum_at_k(problem, ik_vals::NTuple)

Return sorted eigenvalues of the bare Hamiltonian at original-grid index
`ik_vals`, caching the result. Parallelogram grids use one index per dimension;
triangular grids use `(i,)`. Invalid grid indices raise `BoundsError`.
"""
function get_noninteracting_spectrum_at_k end

"""
    get_noninteracting_state_at_k(problem, ik_vals::NTuple)

Return cached bare-Hamiltonian eigenvectors at original-grid index `ik_vals`.
The returned ITensor has indices `(iorbs..., iband)`, with bands ordered by
increasing energy. Invalid grid indices raise `BoundsError`.
"""
function get_noninteracting_state_at_k end
function diagonalize_hamiltonian end
function n_F end
function expected_filling end
function find_μ end
function onehots end

"""
    construct_central_interaction(ft_potential, settings; orbital_indices=())

Construct an instance of [`CentralInteraction`](@ref) using the specified Fourier-transformed potential.

`ft_potential(q)` takes the magnitude of the momentum transfer. Supply a real,
even, orbital-independent potential without any grid-dependent prefactor:

- `ContinuumDomain`: the continuum Fourier transform, in energy × length^D.
  Hartree and Fock use the integration weight `Ωk/(2π)^D`.
- `LatticeBZ`: the lattice Fourier transform, in energy (for example, `q -> U`
  for an on-site coupling). The weight is `Ωk/ΩBZ`, equal to `1/Nk` on a full BZ grid.

`Ωk` is the volume of one momentum cell and `ΩBZ` the reciprocal primitive-cell
volume. See [`get_momentum_weight`](@ref). A continuum Fourier potential used
with `LatticeBZ` must first be divided by the real-space primitive-cell volume.
Include physical Fourier factors such as Coulomb's `2π` and provide a finite
value at `q=0` when the bare potential is singular. For screened 2D Coulomb:
```julia
ft_potential = q -> 2π * coupling / sqrt(q^2 + screening^2)
```

For a density-density potential depending on selected orbital states, pass their
names, e.g. `orbital_indices=(:iSL,)`. The callback becomes `ft_potential(q,a,b)`,
where `a` and `b` are NamedTuples containing only these names and 1-based state
values. For example, `(q,a,b) -> V(q)*exp(-q*d*abs(a.iSL-b.iSL))`.
The result is an [`OrbitalInteraction`](@ref); unselected indices share its table
and BLAS batches. The potential must be finite, real, even in q, and symmetric
under `a,b` exchange. Each particle's orbital state is conserved at the vertex;
general four-orbital scattering is not represented. See the interaction guide.
"""
function construct_central_interaction end

"""
    construct_momentum_conserving_interaction(ft_potential, settings; orbital_indices=())

Construct an instance of [`MomentumConservingInteraction`](@ref) using the specified Fourier-transformed potential.

`ft_potential(q)` takes the momentum-transfer vector. Units and automatic grid
weights are the same as [`construct_central_interaction`](@ref). The potential
must be real, even in `q`, and orbital-independent. For a 2D nearest-neighbor
lattice interaction with coupling `V` and unit lattice spacing:
```julia
ft_potential = q -> 2V * (cos(q[1]) + cos(q[2]))
```

`orbital_indices` has the same meaning as in [`construct_central_interaction`](@ref),
with callback `ft_potential(q,a,b)` receiving the momentum-transfer vector.
"""
function construct_momentum_conserving_interaction end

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
    get_num_gridpoints(momentum_grid::MomentumGrid)

Get the number of momentum states in a grid.

Returns an `Int`.
"""
function get_num_gridpoints end

"""
    get_momentum_weight(grid::MomentumGrid)

Weight of each point in a momentum sum: `Ωk/(2π)^D` for `ContinuumDomain`,
or `Ωk/ΩBZ` for `LatticeBZ`. On a full BZ parallelogram grid this is `1/Nk`;
partial grids retain the same integration measure without renormalizing the patch.

`Ωk = abs(det(hcat(grid.grid_basis...)))` for parallelogram grids, and
`Ωk = sqrt(3)/2 * grid.k_spacing^2` for triangular grids. Each point represents
a full momentum cell, including boundary points. Unsupported grid geometries
and degenerate cells raise `ArgumentError`.

Multiply a density trace or HF energy grid sum by this weight to obtain density
or energy per spatial volume (continuum), or per unit cell (lattice).
"""
function get_momentum_weight end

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

Returns `rotate(tens::FullTensor)` for a uniform-momentum problem. The input
must contain one orbital operator block per point of the problem's triangular
grid. The rotation is active: each block moves to its rotated momentum point.
Returned blocks are independent copies of the input.
"""
function create_C3_grid_rotation end

"""
    create_C6_grid_rotation(problem::HFProblem{D, N, MG})

Creates a function which rotates a tensor represented using a `TriangularGrid` by an angle of ``π/3``. 
    
This function only acts to rotate the momentum grid. Typically, the grid rotation caused by spatial rotations is accompanied by a unitary action on the basis states, which this function does not capture.

Returns `rotate(tens::FullTensor)` for a uniform-momentum problem. The input
must contain one orbital operator block per point of the problem's triangular
grid. The rotation is active: each block moves to its rotated momentum point.
Returned blocks are independent copies of the input.
"""
function create_C6_grid_rotation end

"""
    create_C3_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor)

Creates a function which projects a given state onto the subspace of threefold rotationally symmetric states.
    
This function takes into account the rotation of the momentum grid as well as the unitary operator applied to the basis states through `orbital_operator`. 

Returns `project(tens::FullTensor)` for a uniform-momentum triangular-grid
problem. Averages all three actions `rho -> U * rotate(rho) * U'`. The orbital
operator must be unitary and its third power must be a global phase times the
identity. The input is not mutated.
"""
function create_C3_projection end

"""
    create_C6_projection(problem::HFProblem{D, N, MG}, orbital_operator::ITensor)

Creates a function which projects a given state onto the subspace of sixfold rotationally symmetric states.
    
This function takes into account the rotation of the momentum grid as well as the unitary operator applied to the basis states through `orbital_operator`. 

Returns `project(tens::FullTensor)` for a uniform-momentum triangular-grid
problem. Averages all six actions `rho -> U * rotate(rho) * U'`. The orbital
operator must be unitary and its sixth power must be a global phase times the
identity. The input is not mutated.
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
    multiply_full_tensors(settings::ProblemSettings, T1::ITensor, T2::ITensor)

Computes the matrix product ``T_1 T_2`` of two tensors with full indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full tensors are assumed to be block-diagonal in momentum, corresponding momentum blocks in the two tensors are multiplied together as matrices. The unprimed orbital indices of the tensors are treated as row indices and the primed indices are treated as column indices. 

Returns another `ITensor` with full indices.
"""
function multiply_full_tensors end

"""
    trace_full_tensor(settings::ProblemSettings, T::ITensor)

Computes the trace of a tensor with full indices.

The `settings` parameter is used to identify which indices of the tensor are momentum indices and which are orbital indices. Since full tensors are assumed to be block-diagonal in momentum, the trace is summed across all momentum indices, and only elements with identical primed and unprimed orbital index values are summed.
"""
function trace_full_tensor end

"""
    get_noninteracting_bands(problem::HFProblem; folded=nothing)

Fetches the energy spectrum and eigenstates of the noninteracting Hamiltonian of the given `problem`.

The default representation follows `problem.momentum_structure`: original-grid
bands for `UniformMomentum`, reduced-zone bands for `FoldedMomentum`. Set
`folded=false` to request original-grid bands explicitly, including for folded
problems, or `folded=true` to request reduced-zone bands. The latter requires a
`FoldedMomentum` problem with ordering vectors. `folded=nothing` uses the default.

Each representation has its own cache entry, so alternating requests does not
change either cached eigensystem or the meaning of subsequent default calls.

Returns a tuple with first entry `energies::Vector{Vector{Float64}}` containing the energy spectrum and second entry `eigenstates::Vector{ITensor}` containing the eigenstates of the tensors. The energy values are accessed by `energies[k_idx][band]`. The eigenstates are indexed by `(iorbs..., iband)` where `iband` values are ordered by increasing energy.

For folded outputs, the blocks are in the reduced BZ, and the eigenstates have
an extra local index `ifold` encoding the folding sector. Original-grid outputs
have no folding index, even when the problem uses `FoldedMomentum`.
"""
function get_noninteracting_bands end

"""
    get_noninteracting_state(problem::HFProblem; filling_frac=nothing, μ0=nothing,
        temperature=nothing, folded=nothing)

Fetches the noninteracting ground state `ρ` corresponding to a given filling or chemical potential.

Exactly one of `filling_frac`, `μ0` should be specified. The temperature parameter is used to partially occupy eigenstates which are very close to the chemical potential, which is especially recommended for stability in metallic systems.

The default representation follows the problem's momentum structure, as in
[`get_noninteracting_bands`](@ref). `folded=false` returns an original-grid
`FullTensor`; `folded=true` returns a `FullFoldedTensor` and requires a
`FoldedMomentum` problem. For the bare Hamiltonian these represent the same
physical density; choosing either output does not overwrite the other band cache.
"""
function get_noninteracting_state end

"""
    interpolate_triangular_grid(momentum_grid::TriangularGrid, values::AbstractVector, target::SVector{2,<:Real})

Interpolates a value onto a target point using its values at vertices of a triangular grid.
"""
function interpolate_triangular_grid end

"""
    build_full_tensor(block_fn, momentum_grid_or_settings) -> FullTensor
    build_full_tensor(momentum_grid_or_settings, block_fn) -> FullTensor

Construct a `FullTensor` block-by-block over the momentum grid.

`block_fn` is called as

    block_fn(k, ik_vals)

for each `(ik_vals, k)` returned by

    get_momentum_gridpoints(momentum_grid)

and must return the `ITensor` corresponding to that momentum block. A callback
accepting a single tuple `(k, ik_vals)` is also supported. If both signatures
are applicable, the two-argument form is used. Function-first arguments allow
Julia's `do` syntax, e.g. `build_full_tensor(grid) do (k, ik_vals) ... end`.

The resulting `FullTensor` stores its blocks in the same order as `get_momentum_gridpoints(momentum_grid)`.
"""
function build_full_tensor end

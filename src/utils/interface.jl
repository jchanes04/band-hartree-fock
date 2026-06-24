function compute_noninteracting_spectrum_at_k end
function get_noninteracting_spectrum_at_k end
function diagonalize_hamiltonian end
function get_noninteracting_bands end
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

If `domain` is a `LatticeBZ`, then the default behavior is to use a parallelogram grid with axes parallel
to the reciprocal lattice vectors that spans the entire FBZ. `grid_basis` specifies the reciprocal lattice
vectors used as a basis for the generated grid. `k_rads` specifies the distances along each of the grid
axes that the axis spans in ``k`` space. If both `grid_basis` and `k_rads` are specified, then the directions
of `grid_basis` are used and the magnitudes are normalized to satisfy `k_rads`.

In the default `LatticeBZ` behavior, only one of two opposite "edges" of the grid are populated with points,
since the FBZ forms a torus topologically and two opposite edges are really the same set of points. In all other
cases, this condition is not assumed to be satisfied and all edges are populated with gridpoints.
"""
function construct_parallelogram_grid end

"""
    get_momentum_indices(momentum_grid::MomentumGrid)

Get the momentum grid indices for the given momentum grid.

Note that different grid choices may return different numbers of momentum indices.
"""
function get_momentum_indices end

"""
    get_momentum_gridpoints(momentum_grid::MomentumGrid)

Get an iterable of momentum index values and ``k`` values over the entire momentum grid.

Returns an iterable with entries of the form `(ik_vals, k)` where `ik_vals` is a tuple of index values for
the momentum grid indices and `k` is an `SVector` with the value of ``k`` in the FBZ.
"""
function get_momentum_gridpoints end

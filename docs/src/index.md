# BandHartreeFock Documentation

BandHartreeFock provides a momentum-space interface for Hartree-Fock calculations of lattice and continuum models. The bare Hamiltonian is momentum diagonal; interacting states can remain uniform or break translation symmetry through specified ordering vectors and folded momentum sectors.

This package makes heavy use of ITensors for both user-defined input parameters and results returned from the functions. Refer to the [ITensors documentation](https://docs.itensor.org/ITensors/stable/) for information on how to work with these tensor objects.

## Features

Currently, this package supports:

- Diagonalizing noninteracting Hamiltonians
- Solving Hartree-Fock self-consistency equations with SCF, optimal damping (ODA), or DIIS at fixed filling or chemical potential and finite temperature
- Scalar and orbital-dependent density-density interactions, uniform or folded momentum structure, and custom order parameters
- Computing energies, free energies, Berry curvature, and Chern numbers; see [Analysis](analysis.md) for supported geometries and conventions
- Plotting energy bands, occupations, Berry curvature, order parameters, and convergence traces

See `examples/README.md` in the repository for runnable charge-density-wave,
topological-transition, and continuum spin-polarization examples.

## Basic Usage

The workflow for most projects will look like:
+
    Choose a momentum domain for the problem at hand. If the wrapping of ``k`` around the first Brillouin zone (FBZ) is relevant for the problem at hand, then you should choose [`LatticeBZ`](@ref) and provide the reciprocal lattice basis vectors. If wrapping around the FBZ is not relevant to the problem (usually appears in continuum models), you should choose [`ContinuumDomain`](@ref). If the reciprocal lattice vectors are known, then `LatticeBZ` is usually a safe bet.
+
    Choose a momentum grid within the BZ or continuum cutoff. A parallelogram grid can be created with [`construct_parallelogram_grid`](@ref); continuum domains require an explicit `grid_basis`. Refine the grid and cutoff to check numerical convergence.
+
    Define the settings for the problem at hand. This includes 3 fields: `iorbs`, `momentum_grid`, and `params`. `iorbs` should be a `NamedTuple` of "orbital" ITensor indices which represent extra degrees of freedom at each ``k`` gridpoint. Spin indices, sublattice indices, and atomic orbital indices all belong here. `momentum_grid` should be the grid returned in the previous step. `params` can be a `NamedTuple`, a user-defined struct, or `nothing`; it is for user convenience and is not accessed internally by the solver.
+
    Define the bare Hamiltonian as a `FullTensor`, with one Hermitian ITensor block per momentum point. Each block has indices `(iorbs..., iorbs...')`, with unprimed indices for rows and primed indices for columns. Momentum is represented by the block list, not extra ITensor indices. Use [`build_full_tensor`](@ref) with a callback `(k, ik_vals) -> block`; blocks follow the order returned by [`get_momentum_gridpoints`](@ref).
+
    Define the interaction with [`construct_central_interaction`](@ref) for a radial Fourier potential, or [`construct_momentum_conserving_interaction`](@ref) for a vector-dependent one. Both accept `orbital_indices=(:iSL,)` (or several names) for a density-density potential depending on selected orbital states. See [Orbital-dependent interactions](interactions.md) for layer examples, conventions, and runtime estimates.

    For ease of use, it is recommended that the arguments to the interaction helper function are "curried" by writing functions to define them in terms of the `settings` defined previously. For example, when considering a central interaction, you should write a `create_potential_function(settings::ProblemSettings)` function which uses values from `settings.params` and returns the Fourier transformed potential function ``V(q)``. You can call this function at a later point in your code to obtain ``V`` which can be passed into `construct_central_interaction`.
+
    Choose a Hartree treatment for the problem. In many cases, the Hartree term is known to significantly simplify or cancel due to various physics such as screening, background charges, etc. Currently supported values for the Hartree treatment are [`NoHartree`](@ref), [`NeutralizingBackground`](@ref), and [`FullHartree`](@ref).
+
    Choose a momentum structure for the problem. In a translationally invariant state, density-matrix entries between distinct momenta vanish: ``\langle c_k^\dagger c_{k'} \rangle = 0`` for ``k \ne k'``. This is the [`UniformMomentum`](@ref) structure.

    For translation-symmetry breaking, specify ordering vectors with `FoldedMomentum(Qs=..., truncation_limit=...)`. Folded densities use a `FullFoldedTensor` with one block per reduced-zone momentum and a block-local folding index. These vectors define the allowed ordering ansatz; convergence does not establish a global ground state.
+
    Create an instance of a [`HFProblem`](@ref). The fields `settings`, `hamiltonian`, `interaction`, `hartree_treatment`, and `momentum_structure` are all expected. This is the core struct which future methods to solve, plot, analyze, etc. are called on.
+
    Create a [`SolverSettings`](@ref) with a unique cache `key` and a method: [`NaiveSCF`](@ref), [`ODAMethod`](@ref), or [`DIISMethod`](@ref). Specify exactly one of `filling_frac` or `μ`, and optionally an initial density `ρ0` and positive `temperature`. Call `get_interacting_result(problem, solver_settings)` to obtain the result, and check `result.converged` before interpreting `result.ρ_final`.
+
    Finally, various functions can be called to plot or compute quantities of interest. To obtain quantities like density matrices, energy bands, etc. it is recommended to use functions starting with `get_`, as these functions will attempt to pull results from the cache instead of recomputing (if possible). In general, the heavy use of caching in this package means that different plots and accessor functions can be usually called in succession without much redundant computation.

## Caching

Each problem keeps separate original-grid and folded noninteracting band caches. `get_noninteracting_bands` and `get_noninteracting_state` default to the problem's momentum structure; `folded=false` requests original-grid outputs and `folded=true` requests reduced-zone outputs (requiring `FoldedMomentum`).

Interacting results and bands are cached by `solver_settings.key`. Use distinct keys for different calculations on the same problem, or call `remove_interacting_cache_entry!(problem, key)` before reusing a key with changed settings. Cache hits also reuse the original trace-storage choices. Construct a new `HFProblem` when changing the Hamiltonian, interaction, or grid.

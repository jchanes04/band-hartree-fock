# BandHartreeFock Documentation

The BandHartreeFock library is intended to provide a simple interface to run the most common kinds of Hartree-Fock problems encountered in the analysis of condensed-matter systems. As the inclusion of "Band" in the name may suggest, all of the key functionalities of this package assume that the Hamiltonian of the system at hand is translationally invariant, and therefore works in crystal-momentum space rather than real space.

This package makes heavy use of ITensors for both user-defined input parameters and results returned from the functions. Refer to the [ITensors documentation](https://docs.itensor.org/ITensors/stable/) for information on how to work with these tensor objects.

## Features
Currently, this package supports the following features (with more on the way in the future!)
- Diagonalizing noninteracting Hamiltonians
- Finding ground-state solutions for interacting Hamiltonians with central/momentum-conserving potentials using naive self-consistent Fock iteration
- Creating basic plots of energy bands and filled states at a given filling fraction/chemical potential

## Basic Usage
The workflow for most projects will look like:
+
    Choose a momentum domain for the problem at hand. If the wrapping of ``k`` around the first Brillouin zone (FBZ) is relevant for the problem at hand, then you should choose [`LatticeBZ`](@ref) and provide the reciprocal lattice basis vectors. If wrapping around the FBZ is not relevant to the problem (usually appears in continuum models), you should choose [`ContinuumDomain`](@ref). If the reciprocal lattice vectors are known, then `LatticeBZ` is usually a safe bet.
+
    Choose a momentum grid of points within the FBZ. For many problems, a simple parallelogram grid is sufficient, and can be created using the helper function [`construct_parallelogram_grid`](@ref). Other grids can be constructed using similar helpers. It is important to choose the size/density of the momentum grid to have the right amount of precision to capture the physics of the problem, although some helper functions have defaults which are a good choice for most problems.
+
    Define the settings for the problem at hand. This includes 3 fields: `iorbs`, `momentum_grid`, and `params`. `iorbs` should be a `NamedTuple` of "orbital" ITensor indices which represent extra degrees of freedom at each ``k`` gridpoint. Spin indices, sublattice indices, and atomic orbital indices all belong here. `momentum_grid` should just be the grid struct returned by the helper function in the previous step. `params` should be a struct that you define yourself that includes any numeric parameters that you want to use when constructing Hamiltonians, interactions, order parameters, etc. This field exists solely for user convenience and is not used internally by the solver.
+
    Define the base noninteracting Hamiltonian. The you should write your own code which defines an ITensor with the appropriate indices and entries that represents the Hamiltonian. It is recommended to write a function `construct_hamiltonian(settings::ProblemSettings)` and call this function later to construct the Hamiltonian tensor.

    The Hamiltonian should have indices `iks..., iorbs..., iorbs...'`. This should be interpreted as a collection of Hermitian matrices, one for each ``k`` point, where each matrix has rows and columns defined by `iorbs...` and `iorbs...'` respectively. Note that depending on the momentum grid used, the momentum may be represented by more than one separate index. It is recommended that the helper functions [`get_momentum_indices`](@ref) and [`get_momentum_gridpoints`](@ref) are used to construct the Hamiltonian in a way that is robust to any later changes in problem settings.
+
    Define the interaction with [`construct_central_interaction`](@ref) for a radial Fourier potential, or [`construct_momentum_conserving_interaction`](@ref) for a vector-dependent one. Both accept `orbital_indices=(:iSL,)` (or several names) for a density-density potential depending on selected orbital states. See [Orbital-dependent interactions](interactions.md) for layer examples, conventions, and runtime estimates.

    For ease of use, it is recommended that the arguments to the interaction helper function are "curried" by writing functions to define them in terms of the `settings` defined previously. For example, when considering a central interaction, you should write a `create_potential_function(settings::ProblemSettings)` function which uses values from `settings.params` and returns the Fourier transformed potential function ``V(q)``. You can call this function at a later point in your code to obtain ``V`` which can be passed into `construct_central_interaction`.
+
    Choose a Hartree treatment for the problem. In many cases, the Hartree term is known to significantly simplify or cancel due to various physics such as screening, background charges, etc. Currently supported values for the Hartree treatment are [`NoHartree`](@ref), [`NeutralizingBackground`](@ref), and [`FullHartree`](@ref).
+
    Choose a momentum structure for the problem. If a problem is expected to yield a translationally invariant interacting state (up to lattice periodicity), then the entries of the density matrix corresponding to different ``k`` points are expected to be zero: ``\langle c_k^\dag c_{k'} \rangle = 0``. This gives the density matrix (and Hartree/Fock tensors) a diagonal structure which simplifies many computations. This is the [`UniformMomentum`](@ref) structure. 

    For problems where spontaneous translational symmetry breaking is expected, there is usually some intuition guiding what type of symmetry breaking is expected. To allow the solver to find these symmetry-broken states, a set of ordering vectors should be specified using the [`FoldedMomentum`] structure. Specifying ordering vectors up front increases the solver speed and increases the chances of successful convergence to a ground-state solution. 
+
    Create an instance of a [`HFProblem`](@ref). The fields `settings`, `hamiltonian`, `interaction`, `hartree_treatment`, and `momentum_structure` are all expected. This is the core struct which future methods to solve, plot, analyze, etc. are called on.
+
    For any interacting problems, a Hartree-Fock solver needs to be employed to obtain the interacting solution. Any solver instance requires two things: A unique key which ties the solution to a cache entry, and a method which specifies the solver method and the parameters passed to it. Currently, only the [`NaiveSCF`](@ref) solver method is implemented. The method should be created by calling the specific method constructor with keyword arguments, and the `method` and `key` should be passed into the [`SolverSettings`](@ref) constructor through keyword arguments.
+
    Finally, various functions can be called to plot or compute quantities of interest. To obtain quantities like density matrices, energy bands, etc. it is recommended to use functions starting with `get_`, as these functions will attempt to pull results from the cache instead of recomputing (if possible). In general, the heavy use of caching in this package means that different plots and accessor functions can be usually called in succession without much redundant computation.

## Caching

As noted above, this package makes heavy use of caching to reduce the amount of redundant computation that needs to happen. For a given problem, there is a single cache entry for the noninteracting version of the problem (since there are no solver settings to employ) and multiple cache entries for various interacting versions of the problem with different solver settings. The key passed into the solver settings is used to write to the cache. This means that keys across different solver settings should be kept unique; otherwise, there is a high chance that results from a different solver instance will be incorrectly used in place of the appropriate results for the current solver. 
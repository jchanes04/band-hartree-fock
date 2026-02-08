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
    Define the settings for the problem at hand. This requires the definition of 3 momentum indices, momentum grids (mappings from index numbers to physical momentum values), orbital indices (any other state index besides momentum), and a problem parameters struct. Many problems are 2-dimensional and do not require all 3 momentum indices, so for these problems, `ikz` should be a one-dimensional index and the `kz_grid` should be `[0]`. Each of these settings should be passed into the [`ProblemSettings`](@ref) constructor through keyword arguments.
+
    Defining the problem-specific physics. This requires the definition of a base noninteracting Hamiltonian and an interaction. To define the Hamiltonian, the user should write their own code which generates an ITensor with the following indices: `ikx, iky, ikz, iorbs..., iorbs...'`. This is to be interpreted as a collection of matrices for every ``k`` point with row indices given by `iorbs...` and column indices given by `iorbs...'`. Naturally, this Hamiltonian is expected to be Hermitian.

    To define the interaction, the user should call the utility functions to create one of the built-in interaction types. Currently, the only nontrivial interaction supported is the [`CentralInteraction`](@ref), which is created by calling the [`construct_central_interaction`](@ref) function with the Fourier transform of the potential as an argument.

    For many classes of problems, the Hartree term will significantly simplify or cancel due to the external environment, which means that specifying the treatment of the Hartree term is essential. Currently, possible values for the Hartree treatment are [`NoHartreee`](@ref), [`NeutralizingBackground`](@ref), and [`FullHartree`](@ref).
    
    It is recommended that the Hamiltonian and interaction are constructed by user-defined functions which take `settings` as an argument, in order to ensure consistent indices and parameter values.
    The Hamiltonian, the interaction, and the settings should be passed into the [`HFProblem`](@ref) constructor through keyword arguments.
+
    For any interacting problems, a Hartree-Fock solver needs to be employed to obtain the interacting solution. Any solver instance requires two things: A unique key which ties the solution to a cache entry, and a method which specifies the solver method and the parameters passed to it. Currently, only the [`NaiveSCF`](@ref) solver method is implemented. The method should be created by calling the specific method constructor with keywork arguments, and the `method` and `key` should be passed into the [`SolverSettings`](@ref) constructor through keyword arguments.
+
    Finally, various functions can be called to plot or compute quantities of interest. To obtain quantities like density matrices, energy bands, etc. it is recommended to use functions starting with `get_`, as these functions will attempt to pull results from the cache instead of recomputing (if possible). In general, the heavy use of caching in this package means that different plots and accessor functions can be usually called in succession without much redundant computation.

## Caching

As noted above, this package makes heavy use of caching to reduce the amount of redundant computation that needs to happen. For a given problem, there is a single cache entry for the noninteracting version of the problem (since there are no solver settings to employ) and multiple cache entries for various interacting versions of the problem with different solver settings. The key passed into the solver settings is used to write to the cache. This means that keys across different solver settings should be kept unique; otherwise, there is a high chance that results from a different solver instance will be incorrectly used in place of the appropriate results for the current solver. 
"""
    naive_SCF(problem::HFProblem, method::NaiveSCF)

Use a naive self-consistent Fock iteration to find the minimum energy state.

Settings for the SCF solver method are passed in through the `method` struct.
This function is called internally by [`get_interacting_state`](@ref) and [`get_interacting_bands`](@ref)
depending on the method passed to them through their `solver_settings`. Unless you want to explicitly
bypass caching, you probably should use one of these instead.
"""
function naive_SCF end

"""
    run_ODA(problem::HFProblem, method::ODAMethod)

Use ODA iteration to find the minimum energy state.

Settings for the ODA solver method are passed in through the `method` struct.
This function is called internally by [`get_interacting_state`](@ref) and [`get_interacting_bands`](@ref)
depending on the method passed to them through their `solver_settings`. Unless you want to explicitly
bypass caching, you probably should use one of these instead.
"""
function run_ODA end

"""
    run_DIIS(problem::HFProblem, method::DIISMethod)

Use DIIS iteration to find the minimum energy state.

Settings for the DIIS solver method are passed in through the `method` struct.
This function is called internally by [`get_interacting_state`](@ref) and [`get_interacting_bands`](@ref)
depending on the method passed to them through their `solver_settings`. Unless you want to explicitly
bypass caching, you probably should use one of these instead.
"""
function run_DIIS end

"""
    get_interacting_state(problem::HFProblem, solver_settings::SolverSettings)

Get the state (density matrix) after solving the interacting Hartree-Fock problem
using the specified `solver_settings`.

The solver settings passed in should include a unique key which is used to associate the result to a
cache entry. If the key already exists in the cache, then cached results may be reused instead
of recomputing.

# `ρ` Indices
`ρ` has full/full-folded indices.
"""
function get_interacting_state end

"""
    get_interacting_bands(problem::HFProblem, solver_settings::SolverSettings)

Get the bands (energies, eigenstates) after solving the interacting Hartree-Fock problem
using the specified `solver_settings`.

The solver settings passed in should include a unique key which is used to associate the result to a
cache entry. If the key already exists in the cache, then cached results may be reused instead
of recomputing.

Returns a tuple with first entry `energies::ITensor` containing the energy spectrum and second entry `eigenstates::ITensor` containing the eigenstates of the tensors. Both tensors share a common index `iband` which is ordered in increasing energy, but cases with degenerate energies may have unstable ordering between degenerate states.

# `energies` Indices
The `energies` tensor has an `iband` index and all momentum indices.

# `eigenstates` Indices
The `eigenstates` tensor has an `iband` index, all momentum indices, and all orbital indices.
"""
function get_interacting_bands end

"""
    naive_SCF(problem::HFProblem, method::NaiveSCF)

Run self-consistent Hartree-Fock iteration with linear density mixing.
Convergence establishes a self-consistent state, not a global energy minimum.

Settings for the SCF solver method are passed in through the `method` struct.
This function is called internally by [`get_interacting_state`](@ref) and [`get_interacting_bands`](@ref)
depending on the method passed to them through their `solver_settings`. Unless you want to explicitly
bypass caching, you probably should use one of these instead.
"""
function naive_SCF end

"""
    run_ODA(problem::HFProblem, method::ODAMethod)

Run Hartree-Fock iteration with optimal damping. Convergence establishes a
self-consistent state, not a global energy minimum.

Settings for the ODA solver method are passed in through the `method` struct.
This function is called internally by [`get_interacting_state`](@ref) and [`get_interacting_bands`](@ref)
depending on the method passed to them through their `solver_settings`. Unless you want to explicitly
bypass caching, you probably should use one of these instead.
"""
function run_ODA end

"""
    run_DIIS(problem::HFProblem, method::DIISMethod)

Run Hartree-Fock iteration with DIIS acceleration. Convergence establishes a
self-consistent state, not a global energy minimum.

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

The solver settings passed in should include a unique key which is used to associate the result to a cache entry. If the key already exists in the cache, then cached results may be reused instead of recomputing.

The returned state is either a `FullTensor` or a `FullFoldedTensor`, depending on the momentum structure of the problem.
"""
function get_interacting_state end

"""
    get_interacting_bands(problem::HFProblem, solver_settings::SolverSettings)

Get the bands (energies, eigenstates) after solving the interacting Hartree-Fock problem
using the specified `solver_settings`.

The solver settings passed in should include a unique key which is used to associate the result to a cache entry. If the key already exists in the cache, then cached results may be reused instead of recomputing.

Returns a tuple with first entry `energies::Vector{Vector{Float64}}` containing the energy spectrum and second entry `eigenstates::Vector{ITensor}` containing the eigenstates of the tensors. The energy values are accessed by `energies[k_idx][band]`. The eigenstates are indexed by `(iorbs..., iband)` where `iband` values are ordered by increasing energy.

For folded problems, blocks are in the reduced BZ and eigenstates have an extra
local index `ifold` encoding the folding sector. The mapping from `ifold` values
to sectors depends on the reduced-zone block.
"""
function get_interacting_bands end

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
- `ikμ1`, `ikμ2`, `ikμ3`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`ρ` has indices `(ikμ1, ikμ2, ikμ3, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the density matrix at each ``k`` point.
"""
function get_interacting_state end

"""
    get_interacting_bands(problem::HFProblem, solver_settings::SolverSettings)

Get the bands (energies, wavefunctions) after solving the interacting Hartree-Fock problem
using the specified `solver_settings`.

The solver settings passed in should include a unique key which is used to associate the result to a
cache entry. If the key already exists in the cache, then cached results may be reused instead
of recomputing. 

# `energies` Indices
- `ikμ1`, `ikμ2`, `ikμ3`: Crystal momentum
- `iband`: Internally created band index

`energies` has indices `(ikμ1, ikμ2, ikμ3, iband)`

# `wavefunctions` Indices
- `ikμ1`, `ikμ2`, `ikμ3`: Crystal momentum
- `iband`: Internally created band index
- `iorbs...`: Problem-specified orbital indices

`wavefunctions` has indices `(ikμ1, ikμ2, ikμ3, iband, iorbs...)`. The orbital indices represent the rows
and the band index represents the columns for the unitary transformation `U` from the computed
band eigenbasis to the orbital basis at each ``k`` point.
"""
function get_interacting_bands end

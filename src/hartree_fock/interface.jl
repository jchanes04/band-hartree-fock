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
    get_interacting_state(problem::HFProblem, method::HFMethod)

Get the state (density matrix, Fock term) after solving the interacting Hartree-Fock problem
using the specified `method`.

The method passed in should include a unique key which is used to associate the result to a
cache entry. If the key already exists in the cache, then cached results may be reused instead
of recomputing.

The Fock term returned does not implicitly include a negative sign.

# `ρ` Indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`ρ` has indices `(ikx, iky, ikz, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the density matrix at each ``k`` point.

# `F` Indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iorbs...`, `iorbs...'`: Problem-specified orbital indices

`F` has indices `(ikx, iky, ikz, iorbs..., iorbs...')`
The two sets of orbital indicesform the rows and columns of the Fock contribution to the
HF Hamiltonian at each ``k`` point.
"""
function get_interacting_state end

"""
    get_interacting_bands(problem::HFProblem, method::HFMethod)

Get the bands (energies, wavefunctions) after solving the interacting Hartree-Fock problem
using the specified `method`.

The method passed in should include a unique key which is used to associate the result to a
cache entry. If the key already exists in the cache, then cached results may be reused instead
of recomputing. 

# `energies` Indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iband`: Internally created band index

`energies` has indices `(ikx, iky, ikz, iband)`

# `wavefunctions` Indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iband`: Internally created band index
- `iorbs...`: Problem-specified orbital indices

`wavefunctions` has indices `(ikx, iky, ikz, iband, iorbs...)`. The orbital indices represent the rows
and the band index represents the columns for the unitary transformation `U` from the computed
band eigenbasis to the orbital basis at each ``k`` point.
"""
function get_interacting_bands end

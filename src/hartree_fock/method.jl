using Parameters

abstract type HFMethod end

"""
Settings for a specific instance of a Hartree-Fock solver.

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `Method::M <: HFMethod`: Method-specific settings for the solver
- `key::Symbol`: Key used to store results in the problem cache. Defaults to `:latest`.
"""
@with_kw struct SolverSettings{M <: HFMethod}
    method::M
    key::Symbol = :latest
end
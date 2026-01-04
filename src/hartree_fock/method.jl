using Parameters

abstract type HFMethod end

@with_kw struct SolverSettings{M <: HFMethod}
    method::M
    key::Symbol = :latest
end
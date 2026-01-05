using Parameters, ITensors

"""
Settings for a specific problem instance, including relevant indices, grids, and parameters.

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `ikx, iky, ikz::Index`: Momentum indices
- `iorbs::NamedTuple`: Named tuple of orbital indices (all indices other than momentum)
- `kx_grid, ky_grid, kz_grid::Vector{Float64}`: Mapping from index values to physical momenta
- `params`: User-created struct of parameters. Used for convenience in accessing parameters
    inside user-created functions.
"""
@with_kw struct ProblemSettings{PP}
    ikx::Index
    iky::Index
    ikz::Index
    iorbs::NamedTuple{<:Any, <:Tuple{Vararg{Index}}}

    kx_grid::Vector{Float64}
    ky_grid::Vector{Float64}
    kz_grid::Vector{Float64}

    params::PP
end

# Use @kwdef to support defaults without breaking tooling
Base.@kwdef mutable struct HFCache
    noninteracting_spectrum_at_k::Dict{NTuple{3, Int}, Vector{Float64}} = Dict()
    noninteracting_bands::Union{Tuple{ITensor, ITensor}, Nothing} = nothing
    interacting_spectrum_at_k::Dict{NTuple{3, Int}, Vector{Float64}} = Dict()
    interacting_bands::Dict{Symbol, Tuple{ITensor, ITensor}} = Dict()
    interacting_state::Dict{Symbol, Tuple{ITensor, ITensor}} = Dict()
end

abstract type AbstractPotential end

struct NoPotential <: AbstractPotential end

"""
Data for a central/momentum-conserving potential interaction.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_central_potential`](@ref BandHartreeFock.Utils.construct_central_potential) function to create the potential.
"""
struct CentralPotential <: AbstractPotential
    tensor::ITensor
end

struct GeneralPotential <: AbstractPotential
    tensor::ITensor
end

"""
Specifications for a physical Hartree-Fock problem, created by the user

# Fields
- `hamiltonian::ITensor`: The base noninteracting Hamiltonian for the problem
- `interaction::AbstractPotential`: Data for a specific type of interaction potential
- `settings::ProblemSettings`: Settings for the specific problem instance

# `hamiltonian` indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`hamiltonian` has indices `(ikx, iky, ikz, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the Hamiltonian matrix at each ``k`` point.
"""
Base.@kwdef struct HFProblem{P <: AbstractPotential}
    hamiltonian::ITensor
    interaction::P
    settings::ProblemSettings
    cache::HFCache = HFCache()
end

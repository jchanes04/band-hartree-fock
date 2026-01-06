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
    interacting_state::Dict{Symbol, ITensor} = Dict()
end

abstract type AbstractPotential end

struct NoPotential <: AbstractPotential end

"""
Data for a central/momentum-conserving potential interaction.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_central_potential`](@ref BandHartreeFock.Utils.construct_central_potential) function to create the potential.
"""
struct CentralPotential <: AbstractPotential
    ft_potential::Function
    tensor::ITensor
end

struct GeneralPotential <: AbstractPotential
    tensor::ITensor
end

abstract type HartreeTreatment end

"""
Specifies that the Hartree term should be included in full during solving.
"""
struct FullHartree <: HartreeTreatment end

"""
Specifies that only non-uniform fluctuations in the Hartree term should be included during solving.

In many cases, this is physically equivalent to enforcing that the system is large
and net-neutrally charged.
"""
struct NeutralizingBackground <: HartreeTreatment end

"""
Specifies that the Hartree term is identically zero and should be ignored during solving.

This condition may arise when considering a problem with a neutralizing background
and where the real-space density is expected to be uniform.
"""
struct NoHartree <: HartreeTreatment end

"""
Specifications for a physical Hartree-Fock problem, created by the user

# Fields
- `hamiltonian::ITensor`: The base noninteracting Hamiltonian for the problem
- `interaction::AbstractPotential`: Data for a specific type of interaction potential
- `hartree_treatment::HartreeTreatment`: How to treat the Hartree term in computation.
    Many common problems have significant simplification or cancellation of this term,
    so a correct choice can significantly speed up computation or, in some cases,
    be critical for computing a physically-meaningful solution.
- `settings::ProblemSettings`: Settings for the specific problem instance

# `hamiltonian` indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`hamiltonian` has indices `(ikx, iky, ikz, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the Hamiltonian matrix at each ``k`` point.
"""
Base.@kwdef struct HFProblem{P <: AbstractPotential, HT <: HartreeTreatment}
    hamiltonian::ITensor
    interaction::P
    hartree_treatment::HT
    settings::ProblemSettings
    cache::HFCache = HFCache()
end

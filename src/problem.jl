using Parameters, ITensors, StaticArrays

abstract type MomentumDomain end
abstract type MomentumGrid{MD} end

struct LatticeBZ <: MomentumDomain
    reciprocal_basis::NTuple{3, NTuple{3, Float64}}
end

struct ContinuumDomain <: MomentumDomain end

struct RectangularGrid{MD, dim} <: MomentumGrid{MD} where dim <: Int
    domain::MD
    dimension::dim
    indices::NTuple{dim, Index}
    grid_k_points::Vector{SVector{dim, Float64}}
    grid_index_points::Vector{SVector{dim, Int}}
end

struct CutoffGrid{MD, dim} <: MomentumGrid{MD} where {MD <: ContinuumDomain, dim <: Int}
    domain::MD
    cutoff::Float64
    dimension::dim
    index::Index
    grid_k_points::Vector{SVector{dim, Float64}}
end

"""
Settings for a specific problem instance, including relevant indices, grids, and parameters.

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `momentum_indices::NTuple{3, Index}`: Momentum indices
- `iorbs::NamedTuple`: Named tuple of orbital indices (all indices other than momentum)
- `momentum_grid::MomentumGrid`: Mapping from index values to physical momenta. 
- `reciprocal_basis::NTuple{3, NTuple{3, Float64}}`: List of reciprocal lattice basis vectors
- `params`: User-created struct of parameters. Used for convenience in accessing parameters
    inside user-created functions.
"""
@with_kw struct ProblemSettings{MG <: MomentumGrid, PP}
    iorbs::NamedTuple{<:Any, <:Tuple{Vararg{Index}}}

    momentum_grid::MG

    params::PP
end

@with_kw struct MomentumFolding
    folding_map::Dict{NTuple{3, Int}, Tuple{Int, Int}}
    unfolding_map::Dict{Tuple{Int, Int}, NTuple{3, Int}}
    RBZ_points::Array{SVector{3, Float64}}
    folding_index::Index
    k_index::Index
    combiner_tens::ITensor
    momentum_conservation_tens::ITensor
end

# Use @kwdef to support defaults without breaking tooling
Base.@kwdef mutable struct HFCache
    momentum_folding::Union{MomentumFolding, Nothing} = nothing
    noninteracting_spectrum_at_k::Dict{NTuple{3, Int}, Vector{Float64}} = Dict()
    noninteracting_bands::Union{Tuple{ITensor, ITensor}, Nothing} = nothing
    interacting_spectrum_at_k::Dict{NTuple{3, Int}, Vector{Float64}} = Dict()
    interacting_bands::Dict{Symbol, Tuple{ITensor, ITensor}} = Dict()
    interacting_state::Dict{Symbol, ITensor} = Dict()
end

abstract type AbstractInteraction end

struct NoInteraction <: AbstractInteraction end

abstract type ContinuumInteraction <: AbstractInteraction end
abstract type LatticeInteraction <: AbstractInteraction end

"""
Data for a central/momentum-conserving interaction.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_central_interaction`](@ref BandHartreeFock.Utils.construct_central_interaction) function to create the interaction.
"""
struct CentralContinuumInteraction <: ContinuumInteraction
    ft_potential::Function
    tensor::ITensor
end

struct GeneralInteraction <: AbstractInteraction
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

abstract type MomentumStructure end

struct UniformMomentum <: MomentumStructure end

@with_kw struct FoldedMomentum{N} <: MomentumStructure
    Qs::NTuple{N, SVector{3, Float64}}
    truncation_limit = 2
end

"""
Specifications for a physical Hartree-Fock problem, created by the user

# Fields
- `hamiltonian::ITensor`: The base noninteracting Hamiltonian for the problem
- `interaction::AbstractInteraction`: Data for a specific type of interaction potential
- `hartree_treatment::HartreeTreatment`: How to treat the Hartree term in computation.
    Many common problems have significant simplification or cancellation of this term,
    so a correct choice can significantly speed up computation or, in some cases,
    be critical for computing a physically-meaningful solution.
- `settings::ProblemSettings`: Settings for the specific problem instance

# `hamiltonian` indices
- `ikμ1`, `ikμ2`, `ikμ2`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`hamiltonian` has indices `(ikμ1, ikμ2, ikμ3, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the Hamiltonian matrix at each ``k`` point.
"""
Base.@kwdef struct HFProblem{P <: AbstractInteraction, HT <: HartreeTreatment, MS <: MomentumStructure, PS <: ProblemSettings}
    hamiltonian::ITensor
    interaction::P
    hartree_treatment::HT
    momentum_structure::MS
    settings::PS
    cache::HFCache = HFCache()
end

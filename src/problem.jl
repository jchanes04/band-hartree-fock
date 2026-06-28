using Parameters, ITensors, StaticArrays

abstract type MomentumDomain{D} end
abstract type MomentumGrid{D, N} end

"""
Momentum domain for problems with well-defined reciprocal lattice vectors and FBZ.

The reciprocal lattice vectors will be used by the solver to wrap momenta to the FBZ when appropriate.

# Fields
- `reciprocal_basis::NTuple{D, SVector{D, Float64}}`: Reciprocal lattice vectors for the FBZ
"""
struct LatticeBZ{D} <: MomentumDomain{D}
    reciprocal_basis::NTuple{D, SVector{D, Float64}}
end

"""
Momentum domain for problems without a well-defined FBZ.

Momenta will not be wrapped by the solver at any point.
"""
struct ContinuumDomain{D} <: MomentumDomain{D} end

"""
A rectangular/parallelogram grid with evenly spaced gridpoints.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_parallelogram_grid`](@ref BandHartreeFock.Utils.construct_parallelogram_grid) function to create the grid.
"""
struct ParallelogramGrid{MD <: MomentumDomain, D} <: MomentumGrid{D, D}
    domain::MD
    indices::NTuple{D, Index}
    grid_k_points::Vector{SVector{D, Float64}}
    grid_index_points::Vector{NTuple{D, Int}}
    wrap_edges::Bool
    grid_basis::NTuple{D, SVector{D, Float64}}
end

struct TriangularGrid{MD <: MomentumDomain, D} <: MomentumGrid{D, 1}
    domain::MD
    index::Index
    num_layers::Int
    k_spacing::Float64
    grid_k_points::Vector{SVector{D, Float64}}
end

struct CutoffGrid{D} <: MomentumGrid{D, 1}
    domain::ContinuumDomain
    cutoff::Float64
    index::Index
    grid_k_points::Vector{SVector{D, Float64}}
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
struct ProblemSettings{D, N, MG <: MomentumGrid{D, N}, PP}
    iorbs::NamedTuple{<:Any, <:Tuple{Vararg{Index}}}

    momentum_grid::MG

    params::PP
end

ProblemSettings(; iorbs, momentum_grid, params) = ProblemSettings(iorbs, momentum_grid, params)

@with_kw struct MomentumFolding{D, N}
    folding_map::Dict{NTuple{N, Int}, Tuple{Int, Int}}
    unfolding_map::Dict{Tuple{Int, Int}, NTuple{N, Int}}
    RBZ_points::Vector{SVector{D, Float64}}
    folding_index::Index
    k_index::Index
    combiner_tens::ITensor
    momentum_conservation_tens::ITensor
end

abstract type OrderParameter end

@with_kw struct HFResult
    ρ_final::ITensor
    converged::Bool
    preloaded::Bool
    n_iter::Int
    errors::Vector{Float64}
    energies::Union{Nothing, Vector{Float64}}
    ρ_trace::Union{Nothing, Vector{ITensor}}
    order_param_trace::Union{Nothing, Array{ComplexF64, 2}}
    order_params::Union{Nothing, Vector{OrderParameter}}
end

# Use explicit constructor to support defaults without breaking tooling
mutable struct HFCache{D, N}
    momentum_folding::Union{MomentumFolding{D}, Nothing}
    noninteracting_spectrum_at_k::Dict{NTuple{N, Int}, Vector{Float64}}
    noninteracting_state_at_k::Dict{NTuple{N, Int}, ITensor}
    noninteracting_bands::Union{Tuple{ITensor, ITensor}, Nothing}
    interacting_spectrum_at_k::Dict{Symbol, Dict{NTuple{N, Int}, Vector{Float64}}}
    interacting_bands::Dict{Symbol, Tuple{ITensor, ITensor}}
    interacting_result::Dict{Symbol, HFResult}
end

abstract type AbstractInteraction end

struct NoInteraction <: AbstractInteraction end

"""
Data for a central/momentum-conserving interaction.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_central_interaction`](@ref BandHartreeFock.Utils.construct_central_interaction) function to create the interaction.
"""
struct CentralInteraction <: AbstractInteraction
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

"""
A momentum structure that assumes that there is no spontaneous translational symmetry breaking.
"""
struct UniformMomentum <: MomentumStructure end

@with_kw struct FoldedMomentum{N_fold, D} <: MomentumStructure
    Qs::NTuple{N_fold, SVector{D, Float64}}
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
struct HFProblem{
    D,
    N,
    MG <: MomentumGrid{D},
    P  <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: MomentumStructure
}
    hamiltonian::ITensor
    interaction::P
    hartree_treatment::HT
    momentum_structure::MS
    settings::ProblemSettings{D, N, MG}
    cache::HFCache{D, N}
end

function HFProblem(;
    hamiltonian::ITensor,
    interaction::P,
    hartree_treatment::HT,
    momentum_structure::MS,
    settings::ProblemSettings
) where {P, HT, MS}
    D  = typeof(settings).parameters[1]
    N  = typeof(settings).parameters[2]

    cache = HFCache{D, N}(
        nothing, # momentum_folding
        Dict{NTuple{N, Int}, Vector{Float64}}(), # noninteracting_spectrum_at_k
        Dict{NTuple{N, Int}, ITensor}(), # noninteracting_state_at_k
        nothing, # noninteracting_bands
        Dict{Symbol, Dict{NTuple{N, Int}, Vector{Float64}}}(), # interacting_spectrum_at_k
        Dict{Symbol, Tuple{ITensor, ITensor}}(), # interacting_bands
        Dict{Symbol, HFResult}() # interacting_result
    )

    HFProblem(
        hamiltonian,
        interaction,
        hartree_treatment,
        momentum_structure,
        settings,
        cache
    )
end

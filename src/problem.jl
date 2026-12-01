using Parameters, ITensors, StaticArrays, FunctionWrappers
import FunctionWrappers: FunctionWrapper

abstract type MomentumDomain{D} end
abstract type MomentumGrid{D, N} end

"""
Momentum domain for problems with well-defined reciprocal lattice vectors and FBZ.

The reciprocal lattice vectors will be used by the solver to wrap momenta to the FBZ when appropriate.
Interactions use lattice Fourier potentials in energy units; momentum sums are normalized per unit cell.

# Fields
- `reciprocal_basis::NTuple{D, SVector{D, Float64}}`: Reciprocal lattice vectors for the FBZ
"""
struct LatticeBZ{D} <: MomentumDomain{D}
    reciprocal_basis::NTuple{D, SVector{D, Float64}}
end

"""
Momentum domain for problems without a well-defined FBZ.

Momenta will not be wrapped by the solver at any point.
Interactions use continuum Fourier potentials in energy × length^D, integrated with `d^Dk/(2π)^D`.
"""
struct ContinuumDomain{D} <: MomentumDomain{D} end

"""
A rectangular/parallelogram grid with evenly spaced gridpoints.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_parallelogram_grid`](@ref BandHartreeFock.Utils.construct_parallelogram_grid) function to create the grid.
"""
struct ParallelogramGrid{MD <: MomentumDomain, D} <: MomentumGrid{D, D}
    domain::MD
    grid_k_points::Vector{SVector{D, Float64}}
    grid_index_points::Vector{NTuple{D, Int}}
    wrap_edges::Bool
    grid_basis::NTuple{D, SVector{D, Float64}}
end

"""
A triangular grid with evenly spaced gridpoints.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_triangular_grid`](@ref BandHartreeFock.Utils.construct_triangular_grid) function to create the grid.
"""
struct TriangularGrid{MD <: MomentumDomain, D} <: MomentumGrid{D, 1}
    domain::MD
    num_layers::Int
    offset_angle::Float64
    k_spacing::Float64
    grid_k_points::Vector{SVector{D, Float64}}
end

"""
A grid with a defined momentum cutoff and number of gridpoints. This grid type does not guarantee any kind of symmetry of its gridpoints, but the angular density and maximum momentum in every direction is as close to uniform as possible.

This grid is not yet implemented into the rest of the library.
"""
struct CutoffGrid{D} <: MomentumGrid{D, 1}
    domain::ContinuumDomain{D}
    cutoff::Float64
    grid_k_points::Vector{SVector{D, Float64}}
end

"""
Settings for a specific problem instance, including relevant indices, grids, and parameters.

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `iorbs::NamedTuple`: Named tuple of orbital indices (all indices other than momentum)
- `momentum_grid::MomentumGrid`: An instance of a momentum grid, which containts information about the gridpoints that are sampled and their overall structure.
- `params`: User-created struct of parameters. Used for convenience in accessing parameters inside user-created functions, but is not accessed by any internal functionality.
"""
struct ProblemSettings{D, N, MG <: MomentumGrid{D, N}, PP, OT <: NamedTuple{<:Any, <:Tuple{Vararg{Index{Int64}}}}}
    iorbs::OT

    momentum_grid::MG

    params::PP
end

ProblemSettings(; iorbs, momentum_grid, params) = ProblemSettings(iorbs, momentum_grid, params)

@with_kw struct MomentumFolding{D, N, N_fold}
    folding_map::Dict{NTuple{N, Int}, Tuple{Int, Int}}
    unfolding_map::Dict{Tuple{Int, Int}, NTuple{N, Int}}
    RBZ_points::Vector{SVector{D, Float64}}

    RBZ_fold_to_m::Vector{Vector{NTuple{N_fold, Int}}} # [ikr][ifold] -> fold offset tuple
    RBZ_m_to_fold::Vector{Dict{NTuple{N_fold, Int}, Int}} # [ikr][fold offset tuple] -> ifold
    folding_indices::Vector{Index{Int64}}
    canonical_mappings::Dict{NTuple{N_fold, Int}, NTuple{N_fold, Int}}
    # Physical momentum indices and transfer channels for folded interactions.
    RBZ_momentum_indices::Vector{Vector{Int}}
    output_channels::Vector{Matrix{Int}}
    # Each source is (physical momentum, RBZ block, fold row, fold column).
    sources::Vector{Vector{NTuple{4,Int}}}
end

abstract type AbstractFullTensor{N} end

@with_kw struct FullTensor{N} <: AbstractFullTensor{N}
    tensors::Vector{ITensor}
end

@with_kw struct FullFoldedTensor <: AbstractFullTensor{1}
    tensors::Vector{ITensor}
end

abstract type OrderParameter end

"""
The result of a Hartree-Fock solution, including metadata about the solver termination and intermediate values

# Fields
- `ρ_final::AbstractFullTensor`: The final converged density matrix from Hartree-Fock iteration
- `converged::Bool`: Whether the solver terminated from error crossing below the configured convergence threshold, or for another reason
- `preloaded::Bool`: Whether the result tensor was directly loaded from memory through the preload utility functions or not
- `n_iter::Int`: The number of iterations of the solver before termination
- `errors::Vector{Float64}`: A list of the iteration errors throughout the solving process. Depending on the settings passed to the solver, the length may or may not be the same as `n_iter`. 
- `energies::Vector{Float64}`: (Optional) Currently unused
- `ρ_trace::Vector{AbstractFullTensor}`: (Optional) A list of ρ tensors recorded throughout the solving process. Depending on the settings passed to the solver, the length may or may not be the same as `n_iter`
- `order_param_trace::Array{ComplexF64, 2}`: (Optional) The values of one or more order parameters evaluated throughout the solving process. Depending on the settings passed to the solver, the length may or may not be the same as `n_iter`
- `order_params::Vector{OrderParameter}`: (Optional) The order parameters that were evaluated to obtain the values in `order_param_trace`

# `ρ_final`, `ρ_trace` Indices
Both `ρ_final` and the elements of `ρ_trace` have full/full-folded indices.
"""
@with_kw struct HFResult{TensType <: AbstractFullTensor}
    ρ_final::TensType
    converged::Bool
    preloaded::Bool
    n_iter::Int
    errors::Vector{Float64}
    energies::Union{Nothing, Vector{Float64}}
    ρ_trace::Union{Nothing, Vector{TensType}}
    order_param_trace::Union{Nothing, Array{ComplexF64, 2}}
    order_params::Union{Nothing, Vector{OrderParameter}}
end

# Use explicit constructor to support defaults without breaking tooling
mutable struct HFCache{D, N, N_fold, TensType <: AbstractFullTensor}
    momentum_folding::Union{MomentumFolding{D, N, N_fold}, Nothing}
    noninteracting_spectrum_at_k::Dict{NTuple{N, Int}, Vector{Float64}}
    noninteracting_state_at_k::Dict{NTuple{N, Int}, ITensor}
    # Original-grid and reduced-zone eigensystems must never share an entry.
    noninteracting_bands::Union{
        Tuple{Vector{Vector{Float64}}, Vector{ITensor}},
        Nothing
    }
    folded_noninteracting_bands::Union{
        Tuple{Vector{Vector{Float64}}, Vector{ITensor}},
        Nothing
    }
    interacting_bands::Dict{
        Symbol,
        Tuple{Vector{Vector{Float64}}, Vector{ITensor}}
    }
    interacting_result::Dict{Symbol, HFResult{TensType}}
    prepared_reference::Union{TensType, Nothing}
    reference_self_energy::Union{TensType, Nothing}
end

abstract type AbstractInteraction end

struct NoInteraction <: AbstractInteraction end

"""
Data for a central and momentum-conserving interaction.

This struct should generally not be constructed directly in user-side code.
Instead, use the [`construct_central_interaction`](@ref BandHartreeFock.Utils.construct_central_interaction) function to create the interaction.
"""
struct CentralInteraction <: AbstractInteraction
    ft_potential::FunctionWrapper{Float64, Tuple{Float64}}
    values::Matrix{Float64}
end

"""
Data for a vector-dependent, momentum-conserving interaction.

Construct with [`construct_momentum_conserving_interaction`](@ref BandHartreeFock.Utils.construct_momentum_conserving_interaction).
"""
struct MomentumConservingInteraction{D} <: AbstractInteraction
    ft_potential::FunctionWrapper{Float64, Tuple{SVector{D, Float64}}}
    values::Matrix{Float64}
end

"""
Real, even density-density potential depending on selected orbital indices.
Created with `construct_central_interaction` or
`construct_momentum_conserving_interaction` and `orbital_indices`.
`values[k,kp,a,b]` stores only the selected orbital states, never spectator indices.
The vertex conserves each particle's orbital state; orbital coherences are retained
in exchange. This is not a general four-orbital scattering vertex.
"""
struct OrbitalInteraction{F,I<:NamedTuple} <: AbstractInteraction
    ft_potential::F
    orbital_indices::I
    values::Array{Float64,4}
end

const RealMomentumInteraction = Union{CentralInteraction,MomentumConservingInteraction,OrbitalInteraction}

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

@with_kw struct FoldedMomentum{N_fold, D, FuncType <: Function} <: MomentumStructure
    Qs::NTuple{N_fold, SVector{D, Float64}}
    truncation_limit::Int = 2
    k_tol::Float64 = 1e-12
    select_representative::Union{FuncType, Nothing} = nothing
end

# Infer a concrete function parameter even when the optional selector is absent.
FoldedMomentum(Qs::NTuple{NF,SVector{D,Float64}},limit::Integer,tol::Real,::Nothing) where {NF,D} =
    FoldedMomentum{NF,D,typeof(identity)}(Qs,limit,tol,nothing)
# Construct a folded momentum structure with the default tolerance and selector.
FoldedMomentum(Qs::NTuple{NF,SVector{D,Float64}},limit::Int=2) where {NF,D} =
    FoldedMomentum(Qs,limit,1e-12,nothing)

"""
Specifications for a physical Hartree-Fock problem, created by the user

# Fields
- `hamiltonian::FullTensor`: The base noninteracting Hamiltonian for the problem
- `interaction::AbstractInteraction`: Data for a specific type of interaction potential
- `hartree_treatment::HartreeTreatment`: How to treat the Hartree term in computation.
    Many common problems have significant simplification or cancellation of this term,
    so a correct choice can significantly speed up computation or, in some cases,
    be critical for computing a physically-meaningful solution.
- `settings::ProblemSettings`: Settings for the specific problem instance
- `reference_density`: Optional fixed physical density whose Hartree and exchange
  self-energies are subtracted. Defaults to `nothing`, preserving the original
  behavior. The constructor copies and validates it; build a new problem to change
  the reference. A uniform `FullTensor` reference can also be used with folded
  momentum. Initial states, filling constraints, and results remain full densities.
"""
struct HFProblem{
    D,
    N,
    MG <: MomentumGrid{D, N},
    P  <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: MomentumStructure,
    PS <: ProblemSettings{D, N, MG},
    C <: HFCache{D, N}
}
    hamiltonian::FullTensor{N}
    interaction::P
    hartree_treatment::HT
    momentum_structure::MS
    settings::PS
    reference_density::Union{AbstractFullTensor, Nothing}
    cache::C
end

function HFProblem(;
    hamiltonian::FullTensor,
    interaction::P,
    hartree_treatment::HT,
    momentum_structure::MS,
    settings::ProblemSettings,
    reference_density::Union{AbstractFullTensor, Nothing} = nothing
) where {P, HT, MS}
    D  = typeof(settings).parameters[1]
    N  = typeof(settings).parameters[2]

    if MS <: UniformMomentum
        N_fold = 0
        TensType = FullTensor{N}
    else
        N_fold = MS.parameters[1]
        TensType = FullFoldedTensor
    end

    cache = HFCache{D, N, N_fold, TensType}(
        nothing, # momentum_folding
        Dict{NTuple{N, Int}, Vector{Float64}}(), # noninteracting_spectrum_at_k
        Dict{NTuple{N, Int}, ITensor}(), # noninteracting_state_at_k
        nothing, # noninteracting_bands
        nothing, # folded_noninteracting_bands
        Dict{
            Symbol,
            Union{
                Tuple{ITensor, ITensor},
                Tuple{Vector{Vector{Float64}}, Vector{ITensor}}
            }
        }(), # interacting_bands
        Dict{Symbol, HFResult{TensType}}(), # interacting_result
        nothing, # prepared_reference
        nothing # reference_self_energy
    )

    problem = HFProblem(
        hamiltonian,
        interaction,
        hartree_treatment,
        momentum_structure,
        settings,
        deepcopy(reference_density),
        cache
    )
    if reference_density !== nothing
        cache.prepared_reference = Utils._prepare_reference_density(problem)
    end
    return problem
end

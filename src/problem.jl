using Parameters, ITensors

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

struct CentralPotential <: AbstractPotential
    tensor::ITensor
end

struct GeneralPotential <: AbstractPotential
    tensor::ITensor
end

Base.@kwdef struct HFProblem{P <: AbstractPotential}
    hamiltonian::ITensor
    interaction::P
    settings::ProblemSettings
    cache::HFCache = HFCache()
end

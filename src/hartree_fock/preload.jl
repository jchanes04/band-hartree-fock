using ITensors, Parameters
using ..BandHartreeFock: HFProblem

function preload_result(problem::HFProblem, key::Symbol; ρ_final::Union{ITensor, Nothing} = nothing)
    result = HFResult(
        ρ_final = ρ_final,
        converged = true,
        preloaded = true,
        n_iter = 0,
        errors = Float64[],
        energies = nothing,
        ρ_trace = nothing,
        order_param_trace = nothing,
        order_params = nothing
    )

    problem.cache.interacting_result[key] = result

    return result
end

function replace_ρ_indices_by_tag(problem::HFProblem, ρ::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    
    problem_indices = [
        get_momentum_indices(momentum_grid)...,
        iorbs...
    ]
    index_lookup = Dict{Tuple{String, Int}, Index}()

    for iprob in problem_indices
        index_lookup[(string(tags(iprob)), dim(iprob))] = iprob
    end
    
    ρ_indices = inds(ρ)
    new_indices = Index[]

    for iρ in ρ_indices
        key = (string(tags(iρ)), dim(iρ))
        
        if !haskey(index_lookup, key)
            throw(ErrorException("Failed to find matching index for $iρ"))
        end

        push!(new_indices, prime(index_lookup[key], plev(iρ)))
    end

    return replaceinds(ρ, ρ_indices, new_indices)
end

struct FetchPreload <: HFMethod end

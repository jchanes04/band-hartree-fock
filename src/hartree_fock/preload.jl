using ITensors, Parameters
using ..BandHartreeFock: HFProblem

function preload_result(
    problem::HFProblem,
    key::Symbol;
    ρ_final::Union{FullTensor, FullFoldedTensor, Nothing} = nothing,
    energies::Union{Vector{Vector{Float64}}, Nothing} = nothing
)
    result = HFResult(
        ρ_final = ρ_final,
        converged = true,
        preloaded = true,
        n_iter = 0,
        errors = Float64[],
        energies = energies,
        ρ_trace = nothing,
        order_param_trace = nothing,
        order_params = nothing
    )

    problem.cache.interacting_result[key] = result

    return result
end

function replace_indices_by_tag(
    T::ITensor,
    problem_indices
)
    index_lookup = Dict{Tuple{String, Int}, Index}()

    for iprob in problem_indices
        key = (string(tags(iprob)), dim(iprob))

        haskey(index_lookup, key) && throw(ArgumentError(
            "Problem contains multiple indices matching tags/dimension $key."
        ))

        index_lookup[key] = iprob
    end

    old_indices = inds(T)
    new_indices = Index[]

    for iT in old_indices
        key = (string(tags(iT)), dim(iT))

        if !haskey(index_lookup, key)
            throw(ErrorException(
                "Failed to find problem index matching loaded index $iT"
            ))
        end

        push!(
            new_indices,
            prime(index_lookup[key], plev(iT))
        )
    end

    return replaceinds(T, old_indices, new_indices)
end

function replace_ρ_indices_by_tag(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ::FullTensor{N}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs = problem.settings

    num_gridpoints = get_num_gridpoints(momentum_grid)

    length(ρ.tensors) == num_gridpoints || throw(DimensionMismatch(
        "Loaded density matrix has $(length(ρ.tensors)) momentum blocks, " *
        "expected $num_gridpoints."
    ))

    orb_inds = Tuple(values(iorbs))

    return FullTensor{N}(
        tensors = [
            replace_indices_by_tag(T, orb_inds)
            for T in ρ.tensors
        ]
    )
end

function replace_ρ_indices_by_tag(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)
    orb_inds = Tuple(values(iorbs))

    length(ρ.tensors) == length(folding_indices) || throw(DimensionMismatch(
        "Loaded density matrix has $(length(ρ.tensors)) RBZ blocks, " *
        "expected $(length(folding_indices))."
    ))

    result_tensors = Vector{ITensor}(undef, length(folding_indices))

    for ikr in eachindex(folding_indices)
        problem_indices = (
            folding_indices[ikr],
            orb_inds...
        )

        result_tensors[ikr] =
            replace_indices_by_tag(
                ρ.tensors[ikr],
                problem_indices
            )
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

struct FetchPreload <: HFMethod end

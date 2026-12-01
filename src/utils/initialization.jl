using Parameters, StaticArrays, FunctionWrappers
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, MomentumGrid, LatticeBZ, MomentumDomain
import FunctionWrappers: FunctionWrapper

function construct_folded_ρ0(
    problem::HFProblem{D, N, MG, P, HT, MS};
    occupation::Number = 0.5, coherence::Number = 0.0, orbital::Int = 1
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    # This simple interface assumes one orbital index.
    length(orb_inds) == 1 || throw(ArgumentError(
        "The `orbital` convenience interface currently requires " *
        "exactly one orbital index."
    ))

    iorb = only(orb_inds)
    iorb_p = only(orb_inds_p)

    1 <= orbital <= dim(iorb) || throw(ArgumentError(
        "orbital=$orbital is outside the valid range 1:$(dim(iorb))."
    ))

    nkr = length(folding_indices)
    blocks = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]
        ifold_p = prime(ifold)

        ρk = ITensor(ComplexF64, ifold, ifold_p, iorb, iorb_p)

        # Populate all folds which physically exist at this RBZ point.
        for α in eachval(ifold), β in eachval(ifold)
            value = α == β ? occupation : coherence

            ρk[
                ifold   => α,
                ifold_p => β,
                iorb    => orbital,
                iorb_p  => orbital
            ] = value
        end

        blocks[ikr] = ρk
    end

    return FullFoldedTensor(
        tensors = blocks
    )
end

function construct_folded_ρ0(
    f::F,
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {
    D,
    N,
    N_fold,
    N_orb,
    F <: FunctionWrapper{
        ComplexF64,
        Tuple{
            SVector{D, Float64},
            SVector{D, Float64},
            NTuple{N_orb, Int},
            NTuple{N_orb, Int}
        }
    },
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack momentum_grid, iorbs = problem.settings

    folding_indices = get_folding_indices(problem)
    _, unfolding_map = get_folding_maps(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    nkr = length(folding_indices)
    blocks = Vector{ITensor}(undef, nkr)

    k_map = Dict{NTuple{N, Int64}, SVector{D, Float64}}()
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        k_map[ik_vals] = k
    end

    for ikr in 1:nkr
        ifold = folding_indices[ikr]
        ifold_p = prime(ifold)

        ρk = ITensor(
            ComplexF64,
            ifold,
            ifold_p,
            orb_inds...,
            orb_inds_p...
        )

        for α in eachval(ifold), β in eachval(ifold)
            ik_vals_α = unfolding_map[(ikr, α)]
            ik_vals_β = unfolding_map[(ikr, β)]

            kα = k_map[ik_vals_α]
            kβ = k_map[ik_vals_β]

            # Iterate over the Cartesian product of all orbital values.
            orb_ranges = map(i -> 1:dim(i), orb_inds)

            for orb_row in Iterators.product(orb_ranges...),
                orb_col in Iterators.product(orb_ranges...)

                value = f(kα, kβ, orb_row, orb_col)

                iszero(value) && continue

                ρk[
                    ifold => α,
                    ifold_p => β,
                    (
                        iorb => val
                        for (iorb, val) in zip(orb_inds, orb_row)
                    )...,
                    (
                        iorb => val
                        for (iorb, val) in zip(orb_inds_p, orb_col)
                    )...
                ] = value
            end
        end

        blocks[ikr] = ρk
    end

    return FullFoldedTensor(tensors = blocks)
end

using LinearAlgebra

function add_fold_coherence(
    problem::HFProblem,
    ρ::FullFoldedTensor,
    ϵ::Real
)
    folding_indices = get_folding_indices(problem)

    result_tensors = Vector{ITensor}(undef, length(ρ.tensors))

    for ikr in eachindex(ρ.tensors)
        ρ_k = ρ.tensors[ikr]

        ifold = folding_indices[ikr]
        ifold_p = prime(ifold)
        nfold = dim(ifold)

        # Nothing can be mixed if there is only one folding sector.
        if nfold <= 1
            result_tensors[ikr] = copy(ρ_k)
            continue
        end

        # --------------------------------------------------------------
        # Construct a small orthogonal/unitary rotation in folding space.
        #
        # K† = -K, so U = exp(ϵ K) is unitary.
        # --------------------------------------------------------------
        K = zeros(Float64, nfold, nfold)

        for α in 1:nfold, β in (α + 1):nfold
            K[α, β] = 1.0
            K[β, α] = -1.0
        end

        # Normalize so that ϵ remains the characteristic rotation scale
        # rather than growing strongly with the number of folding sectors.
        K ./= opnorm(K)

        U = exp(ϵ * K)

        # --------------------------------------------------------------
        # Extract orbital-valued folding blocks
        #
        # blocks[α, β] corresponds to
        #
        #     ρ_{αβ}
        #
        # and retains all orbital indices.
        # --------------------------------------------------------------
        blocks = Matrix{ITensor}(undef, nfold, nfold)

        for α in 1:nfold, β in 1:nfold
            blocks[α, β] =
                ρ_k *
                onehot(ifold => α) *
                onehot(ifold_p => β)
        end

        # --------------------------------------------------------------
        # Compute
        #
        #     ρ'_{ab} = Σ_{αβ}
        #                  U[a,α] ρ_{αβ} U†[β,b]
        #
        #              = Σ_{αβ}
        #                  U[a,α] ρ_{αβ} conj(U[b,β]).
        # --------------------------------------------------------------
        ρ_new = 0.0 * ρ_k

        for a in 1:nfold, b in 1:nfold
            block_new = 0.0 * blocks[1, 1]

            for α in 1:nfold, β in 1:nfold
                coeff = U[a, α] * conj(U[b, β])

                if !iszero(coeff)
                    block_new += coeff * blocks[α, β]
                end
            end

            ρ_new +=
                block_new *
                onehot(ifold => a) *
                onehot(ifold_p => b)
        end

        result_tensors[ikr] = ρ_new
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end

function build_full_tensor(
    block_fn::F,
    momentum_grid::MomentumGrid{D, N}
) where {D, N, F}
    gridpoints = get_momentum_gridpoints(momentum_grid)

    tensors = Vector{ITensor}(undef, length(gridpoints))

    for (i, (ik_vals, k)) in enumerate(gridpoints)
        tensors[i] = applicable(block_fn, k, ik_vals) ?
            block_fn(k, ik_vals) : block_fn((k, ik_vals))
    end

    return FullTensor{N}(tensors)
end

function build_full_tensor(
    block_fn::F,
    settings::ProblemSettings
) where {F}
    return build_full_tensor(block_fn, settings.momentum_grid)
end

build_full_tensor(momentum_grid::MomentumGrid, block_fn::Function) =
    build_full_tensor(block_fn, momentum_grid)
build_full_tensor(settings::ProblemSettings, block_fn::Function) =
    build_full_tensor(block_fn, settings)

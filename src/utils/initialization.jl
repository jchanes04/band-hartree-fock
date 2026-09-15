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
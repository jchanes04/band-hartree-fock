@with_kw struct FoldedOperatorOrderParameter{N_fold} <: OrderParameter
    m_row::NTuple{N_fold, Int}
    m_col::NTuple{N_fold, Int}
    orbital_operator::ITensor
    key::Union{Symbol, Nothing} = nothing
end

function get_local_fold(
    problem::HFProblem{D, N, MG, P, HT, MS}, ikr::Int, m
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    _, RBZ_m_to_fold = get_fold_offset_maps(problem)
    canonical_mappings = get_canonical_folding(problem)
    
    m_to_fold = RBZ_m_to_fold[ikr]

    # Already stored in canonical form.
    α = get(m_to_fold, m, nothing)
    α !== nothing && return α

    # Try equivalent canonical Q-lattice representative.
    m_canonical = get(canonical_mappings, m, nothing)

    m_canonical === nothing && return nothing

    return get(m_to_fold, m_canonical, nothing)
end

function (op::FoldedOperatorOrderParameter{N_fold})(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    # Same trace convention as OperatorOrderParameter.
    op_matrix = swapinds(op.orbital_operator, orb_inds, orb_inds_p)

    Φ = 0.0 + 0.0im
    n_contributing = 0

    for ikr in eachindex(ρ.tensors)
        α = get_local_fold(problem, ikr, op.m_row)
        β = get_local_fold(problem, ikr, op.m_col)

        (α === nothing || β === nothing) && continue

        # This RBZ point may not contain both sectors.
        (α === nothing || β === nothing) && continue

        ifold = folding_indices[ikr]

        ρ_ab = ρ.tensors[ikr] * onehots((ifold, ifold'), (α, β))

        Φ += scalar(ρ_ab * op_matrix)
        n_contributing += 1
    end

    return n_contributing == 0 ? zero(ComplexF64) : Φ / n_contributing
end
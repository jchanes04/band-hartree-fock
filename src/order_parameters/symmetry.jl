struct SymmetryOrderParameter <: OrderParameter
    rotate_ρ::Base.Callable
    orbital_operator::ITensor
    key::Union{Symbol, Nothing}
end

function (op::SymmetryOrderParameter)(problem::HFProblem{D, N, MG, P, HT, MS}, ρ::ITensor) where
    {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack iorbs, momentum_grid = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)

    num_gridpoints = prod(dim, momentum_indices)
    
    iorbs_p = map(prime, iorbs)
    iorbs_pp = map(prime, iorbs_p)
    iorbs_ppp = map(prime, iorbs_pp)

    ρ_rotated = op.rotate_ρ(ρ)
    ρ_swapped = replaceinds(swapprime(ρ_rotated, 0 => 1), momentum_indices_p, momentum_indices)
    U1 = replaceinds(op.orbital_operator, (iorbs...,), (iorbs_pp...,))
    U2_dag = conj(replaceinds(op.orbital_operator, (iorbs..., iorbs_p...), (iorbs_ppp..., iorbs...)))
    ρ_transformed = replaceinds(U1 * ρ_swapped * U2_dag, (iorbs_pp..., iorbs_ppp...), (iorbs..., iorbs_p...))

    return norm(ρ_transformed - ρ) / sqrt(num_gridpoints)
end
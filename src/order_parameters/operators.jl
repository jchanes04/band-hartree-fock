using ITensors, Parameters

struct OperatorOrderParameter <: OrderParameter
    operator::ITensor
    key::Union{Symbol, Nothing}
end

function (op::OperatorOrderParameter)(problem::HFProblem{D, N, MG, P, HT, MS}, ρ::ITensor) where
    {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack iorbs, momentum_grid = problem.settings
    iorbs_p = map(prime, iorbs)

    # Need to swap indices so it behaves like a matrix-product-trace
    # rather than an "inner product"
    op_matrix = swapinds(op.operator, (iorbs...,), (iorbs_p...,))
    return scalar(ρ * op_matrix)
end

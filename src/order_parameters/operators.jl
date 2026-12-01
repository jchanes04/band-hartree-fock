using ITensors, Parameters

struct OperatorOrderParameter <: OrderParameter
    operator::ITensor
    key::Union{Symbol, Nothing}
end

"""
    op(problem, rho::FullTensor)

Evaluate an `OperatorOrderParameter` in each uniform-momentum density block
and sum over the grid. Multiply by `get_momentum_weight(grid)` for a physical
density or expectation per unit cell; divide by grid size for a momentum average.
"""
function (op::OperatorOrderParameter)(
    problem::HFProblem{D, N, MG, P, HT, MS}, ρ::FullTensor{N}
) where {D, N, MG, P, HT, MS <: UniformMomentum}
    length(ρ.tensors) == Utils.get_num_gridpoints(problem.settings.momentum_grid) ||
        throw(DimensionMismatch("Density/grid block counts differ."))
    rows = Tuple(values(problem.settings.iorbs))
    op_matrix = swapinds(op.operator, rows, prime.(rows))
    return sum(block -> scalar(block * op_matrix), ρ.tensors)
end

function (op::OperatorOrderParameter)(problem::HFProblem{D, N, MG, P, HT, MS}, ρ::ITensor) where
    {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack iorbs, = problem.settings
    iorbs_p = map(prime, iorbs)

    # Need to swap indices so it behaves like a matrix-product-trace
    # rather than an "inner product"
    op_matrix = swapinds(op.operator, (iorbs...,), (iorbs_p...,))
    return scalar(ρ * op_matrix)
end

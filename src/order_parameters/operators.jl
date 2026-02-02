using ITensors, Parameters

struct OperatorOrderParameter <: OrderParameter
    operator::ITensor
end

function (op::OperatorOrderParameter)(problem::HFProblem, ρ::ITensor)
    @unpack ikx, iky, ikz, iorbs = problem.settings
    iorbs_p = map(prime, iorbs)

    # Need to swap indices so it behaves like a matrix-product-trace
    # rather than an "inner product"
    op_matrix = swapinds(op.operator, (iorbs...,), (iorbs_p...,))
    return scalar(ρ * op_matrix)
end

struct SymmetryOrderParameter <: OrderParameter
    rotate_ρ::Base.Callable
    orbital_operator::ITensor
    key::Union{Symbol, Nothing}
end

function (op::SymmetryOrderParameter)(
    problem::HFProblem{D, N, MG, P, HT, MS}, ρ::FullTensor{N}
) where {D, N, MG, P, HT, MS <: UniformMomentum}
    ρ_transformed = Utils._transform_orbitals(op.rotate_ρ(ρ), op.orbital_operator)
    return norm(ρ_transformed - ρ) / sqrt(Utils.get_num_gridpoints(problem.settings.momentum_grid))
end

function rotate_C6_triangular_index(ik_val::Int)
    ik_val == 1 && return 1
    group_start = 6 * fld(ik_val - 2, 6) + 1
    return group_start + mod1(rem(ik_val - 2, 6) + 2, 6)
end

function rotate_C3_triangular_index(ik_val::Int)
    ik_val == 1 && return 1
    group_start = 6 * fld(ik_val - 2, 6) + 1
    return group_start + mod1(rem(ik_val - 2, 6) + 3, 6)
end

# An active rotation moves each source block to the rotated momentum point.
function _create_grid_rotation(problem::HFProblem, rotate_index)
    count = get_num_gridpoints(problem.settings.momentum_grid)
    destinations = rotate_index.(1:count)
    return function (rho::FullTensor{N}) where N
        length(rho.tensors) == count || throw(DimensionMismatch("Density/grid block counts differ."))
        blocks = Vector{ITensor}(undef, count)
        for source in 1:count
            blocks[destinations[source]] = copy(rho.tensors[source])
        end
        return FullTensor{N}(blocks)
    end
end

function create_C6_grid_rotation(
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {D, N, MG <: TriangularGrid, P, HT, MS <: UniformMomentum}
    return _create_grid_rotation(problem, rotate_C6_triangular_index)
end

function create_C3_grid_rotation(
    problem::HFProblem{D, N, MG, P, HT, MS}
) where {D, N, MG <: TriangularGrid, P, HT, MS <: UniformMomentum}
    return _create_grid_rotation(problem, rotate_C3_triangular_index)
end

# Conjugate orbital matrices without changing the momentum representation.
function _transform_orbitals(rho::FullTensor{N}, operator::ITensor) where N
    adjoint_operator = _dag_operator_block(operator)
    blocks = [_multiply_operator_blocks(operator,
        _multiply_operator_blocks(block, adjoint_operator)) for block in rho.tensors]
    return FullTensor{N}(blocks)
end

function _create_rotation_projection(problem::HFProblem, operator::ITensor, rotate, order::Int)
    rows = Tuple(values(problem.settings.iorbs))
    matrix = _operator_matrix(operator, rows)
    isapprox(matrix' * matrix, I; atol=1e-12, rtol=1e-10) ||
        throw(ArgumentError("The orbital rotation operator must be unitary."))
    # A projective representation may close up to a global phase (e.g. spin 1/2).
    closure = matrix^order
    isapprox(closure, closure[1, 1] * I; atol=1e-12, rtol=1e-10) ||
        throw(ArgumentError("The orbital rotation must close up to a phase after $order applications."))
    return function (rho::FullTensor)
        total = rho
        rotated = rho
        for _ in 1:order-1
            rotated = _transform_orbitals(rotate(rotated), operator)
            total = total + rotated
        end
        return (1 / order) * total
    end
end

function create_C3_projection(
    problem::HFProblem{D, N, MG, P, HT, MS}, orbital_operator::ITensor
) where {D, N, MG <: TriangularGrid, P, HT, MS <: UniformMomentum}
    return _create_rotation_projection(problem, orbital_operator, create_C3_grid_rotation(problem), 3)
end

function create_C6_projection(
    problem::HFProblem{D, N, MG, P, HT, MS}, orbital_operator::ITensor
) where {D, N, MG <: TriangularGrid, P, HT, MS <: UniformMomentum}
    return _create_rotation_projection(problem, orbital_operator, create_C6_grid_rotation(problem), 6)
end

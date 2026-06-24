using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock
using ..BandHartreeFock: CutoffGrid

function n_F(E, μ, T)
    return 1.0 / (exp((E - μ)/T) + 1.0)
end

function expected_filling(energy_tens::ITensor, μ::Real; T::Real=0.1)
    return sum(map(x -> n_F(x, μ, T), energy_tens))
end

function find_μ(energy_tens::ITensor, num_filled_states::Real; T::Real=0.1)
    min_μ = minimum(energy_tens)
    max_μ = maximum(energy_tens)

    # Include a range underneath minimum energy because Fermi level is not guaranteed to
    # lie in between energies when they are close or T is high
    return find_zero(μ -> expected_filling(energy_tens, μ, T=T) - num_filled_states, (min_μ - 10*T, max_μ + 10*T))
end

function onehots(indices::NTuple{N, Index}, values::NTuple{N, Int64}) where N
    return reduce(
        *,
        onehot(idx => idx_val) for (idx, idx_val) in zip(indices, values)
    )
end

function wrap_index(idx::Index, val::Int64)
    return mod1(val, dim(idx))
end

function get_momentum_indices(grid::ParallelogramGrid)
    return grid.indices
end

function get_momentum_indices(grid::TriangularGrid)
    return (grid.index,)
end

function get_momentum_indices(grid::CutoffGrid)
    return (grid.index,)
end

function get_momentum_gridpoints(grid::ParallelogramGrid)
    return zip(grid.grid_index_points, grid.grid_k_points)
end

function get_momentum_gridpoints(grid::TriangularGrid)
    return [((i,), k) for (i, k) in enumerate(grid.grid_k_points)]
end

function get_momentum_gridpoints(grid::CutoffGrid)
    return [(i,) for i in 1:dim(grid.index)], grid.grid_k_points
end

function get_grid_basis(grid::ParallelogramGrid)
    return grid.grid_basis
end

function permutation_tensor(iperm::Index, inew::Index, perm::Vector{Int})
    result = ITensor(inew, iperm)
    for (newpos, oldpos) in enumerate(perm)
        result[inew => newpos, iperm => oldpos] = 1.0
    end

    return result
end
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

function multiply_full_tensors(settings::ProblemSettings, T1::ITensor, T2::ITensor)
    @unpack momentum_grid, iorbs = settings

    momentum_indices = get_momentum_indices(momentum_grid)
    iorbs_p = map(prime, iorbs)
    iorbs_pp = map(prime, iorbs_p)

    result = ITensor(ComplexF64, momentum_indices..., iorbs..., iorbs_p...)
    for ik_vals in Iterators.product(map(eachval, momentum_indices)...)
        T1_k = T1 * onehots(momentum_indices, ik_vals)
        T2_k = T2 * onehots(momentum_indices, ik_vals)
        
        T1_swapped = swapinds(T1_k, (iorbs_p...,), (iorbs_pp...,))
        T2_swapped = swapinds(T2_k, (iorbs...,), (iorbs_pp...,))
        
        product_k = T1_swapped * T2_swapped

        result += product_k * onehots(momentum_indices, ik_vals)
    end

    return result
end

function multiply_full_folded_tensors(problem::HFProblem, T1::ITensor, T2::ITensor)
    @unpack momentum_grid, iorbs = problem.settings
    ikr, ifold = get_folding_indices(problem)
    
    iorbs_p = map(prime, iorbs)
    iorbs_pp = map(prime, iorbs_p)

    result = ITensor(ComplexF64, ikr, ifold, ifold', iorbs..., iorbs_p...)
    for ikr_val in eachval(ikr)
        T1_k = T1 * onehot(ikr => ikr_val)
        T2_k = T2 * onehot(ikr => ikr_val)
        
        T1_swapped = swapinds(T1_k, (iorbs_p..., ifold'), (iorbs_pp..., ifold''))
        T2_swapped = swapinds(T2_k, (iorbs..., ifold), (iorbs_pp..., ifold''))
        
        product_k = T1_swapped * T2_swapped

        result += product_k * onehot(ikr => ikr_val)
    end

    return result
end

function trace_full_tensor(settings::ProblemSettings, T::ITensor)
    @unpack momentum_grid, iorbs = settings

    orb_traced = T
    for iorb in iorbs
        orb_traced = orb_traced * delta(iorb, iorb')
    end

    return sum(orb_traced)
end

function trace_full_folded_tensor(settings::ProblemSettings, ifold::Index, T::ITensor)
    @unpack momentum_grid, iorbs = settings

    orb_traced = T
    for iorb in iorbs
        orb_traced = orb_traced * delta(iorb, iorb')
    end

    fold_traced = orb_traced * delta(ifold, ifold')

    return sum(fold_traced)
end

function dag_full_tensor(settings::ProblemSettings, T::ITensor)
    @unpack iorbs, = settings

    iorbs_p = map(prime, iorbs)

    swapped = swapinds(T, (iorbs...,), (iorbs_p...,))
    return conj(swapped)
end

function dag_full_folded_tensor(settings::ProblemSettings, ifold::Index, T::ITensor)
    @unpack iorbs, = settings

    iorbs_p = map(prime, iorbs)

    swapped = swapinds(T, (iorbs..., ifold), (iorbs_p..., ifold'))
    return conj(swapped)
end
using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock
using ..BandHartreeFock: CutoffGrid

function n_F(E, μ, T)
    return 1.0 / (exp((E - μ)/T) + 1.0)
end

function expected_filling(energies::AbstractVector{<:Real}, μ::Real; T::Real=0.1)
    return sum(map(x -> n_F(x, μ, T), energies))
end

function expected_filling(energies::AbstractVector{<:AbstractVector{<:Real}}, μ::Real; T::Real=0.1)
    return sum(map(
        elist -> sum(map(x -> n_F(x, μ, T), elist)),
        energies
    ))
end

function find_μ(energy_tens::ITensor, num_filled_states::Real; T::Real=0.1)
    min_μ = minimum(energy_tens)
    max_μ = maximum(energy_tens)

    # Include a range underneath minimum energy because Fermi level is not guaranteed to
    # lie in between energies when they are close or T is high
    return find_zero(μ -> expected_filling(energy_tens, μ, T=T) - num_filled_states, (min_μ - 10*T, max_μ + 10*T))
end

function find_μ(
    energies::AbstractVector{<:AbstractVector{<:Real}},
    num_filled_states::Real;
    T::Real = 0.1
)
    T > 0 || throw(ArgumentError("T must be positive."))

    num_states = sum(length, energies)

    0 < num_filled_states < num_states || throw(
        ArgumentError(
            "At finite temperature, num_filled_states must lie strictly " *
            "between 0 and $num_states; got $num_filled_states."
        )
    )

    min_E = minimum(minimum, energies)
    max_E = maximum(maximum, energies)

    f(μ) = expected_filling(energies, μ; T=T) - num_filled_states

    # Initial physically sensible bracket.
    scale = max(10T, max_E - min_E)

    μ_lo = min_E - scale
    μ_hi = max_E + scale

    # N(μ) is monotonically increasing.
    while f(μ_lo) > 0
        μ_lo -= scale
        scale *= 2
    end

    scale = max(10T, max_E - min_E)

    while f(μ_hi) < 0
        μ_hi += scale
        scale *= 2
    end

    return find_zero(f, (μ_lo, μ_hi))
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

function trace_full_tensor(settings::ProblemSettings, T::ITensor)
    @unpack momentum_grid, iorbs = settings

    orb_traced = T
    for iorb in iorbs
        orb_traced = orb_traced * delta(iorb, iorb')
    end

    return sum(orb_traced)
end

function dag_full_tensor(settings::ProblemSettings, T::ITensor)
    @unpack iorbs, = settings

    iorbs_p = map(prime, iorbs)

    swapped = swapinds(T, (iorbs...,), (iorbs_p...,))
    return conj(swapped)
end

# ----------------------------------------------------------------------
# Single-RBZ-block helpers
# ----------------------------------------------------------------------

"""
Matrix product of two folded blocks at the same reduced momentum.

Both A and B have indices

    (ifold, ifold', iorbs..., iorbs'...)

where `ifold` is local to this RBZ point.
"""
function multiply_folded_blocks(
    iorbs::NamedTuple,
    ifold::Index,
    A::ITensor,
    B::ITensor
)
    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)
    orb_inds_pp = map(prime, orb_inds_p)

    ifold_p = prime(ifold)
    ifold_pp = prime(ifold_p)

    # A:
    #
    #   (row, col)
    #       ->
    #   (row, temporary)
    #
    A_contract = swapinds(
        A,
        (orb_inds_p..., ifold_p),
        (orb_inds_pp..., ifold_pp)
    )

    # B:
    #
    #   (row, col)
    #       ->
    #   (temporary, col)
    #
    B_contract = swapinds(
        B,
        (orb_inds..., ifold),
        (orb_inds_pp..., ifold_pp)
    )

    # Contracts the temporary orbital + folding indices.
    return A_contract * B_contract
end


"""
Trace of a single folded block over both orbital and local folding indices.
"""
function trace_folded_block(
    iorbs::NamedTuple,
    ifold::Index,
    T::ITensor
)
    orb_inds = Tuple(values(iorbs))

    traced = T

    for iorb in orb_inds
        traced *= delta(iorb, prime(iorb))
    end

    traced *= delta(ifold, prime(ifold))

    return sum(traced)
end


"""
Hermitian conjugate of a single folded block.
"""
function dag_folded_block(
    iorbs::NamedTuple,
    ifold::Index,
    T::ITensor
)
    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    swapped = swapinds(
        T,
        (orb_inds..., ifold),
        (orb_inds_p..., prime(ifold))
    )

    return conj(swapped)
end

function multiply_full_folded_tensors(
    problem::HFProblem,
    T1::FullFoldedTensor,
    T2::FullFoldedTensor
)
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    nkr = length(folding_indices)

    length(T1.tensors) == nkr || throw(
        DimensionMismatch(
            "T1 has $(length(T1.tensors)) RBZ blocks, expected $nkr."
        )
    )

    length(T2.tensors) == nkr || throw(
        DimensionMismatch(
            "T2 has $(length(T2.tensors)) RBZ blocks, expected $nkr."
        )
    )

    result_tensors = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]

        result_tensors[ikr] = multiply_folded_blocks(
            iorbs,
            ifold,
            T1.tensors[ikr],
            T2.tensors[ikr]
        )
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end


function trace_full_folded_tensor(
    problem::HFProblem,
    T::FullFoldedTensor
)
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    nkr = length(folding_indices)

    length(T.tensors) == nkr || throw(
        DimensionMismatch(
            "Tensor has $(length(T.tensors)) RBZ blocks, expected $nkr."
        )
    )

    result = zero(ComplexF64)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]

        result += trace_folded_block(
            iorbs,
            ifold,
            T.tensors[ikr]
        )
    end

    return result
end


function dag_full_folded_tensor(
    problem::HFProblem,
    T::FullFoldedTensor
)
    @unpack iorbs = problem.settings

    folding_indices = get_folding_indices(problem)

    nkr = length(folding_indices)

    length(T.tensors) == nkr || throw(
        DimensionMismatch(
            "Tensor has $(length(T.tensors)) RBZ blocks, expected $nkr."
        )
    )

    result_tensors = Vector{ITensor}(undef, nkr)

    for ikr in 1:nkr
        ifold = folding_indices[ikr]

        result_tensors[ikr] = dag_folded_block(
            iorbs,
            ifold,
            T.tensors[ikr]
        )
    end

    return FullFoldedTensor(
        tensors = result_tensors
    )
end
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

    0 <= num_filled_states <= num_states || throw(
        ArgumentError(
            "num_filled_states must lie between 0 and $num_states; got $num_filled_states."
        )
    )

    # Completely empty/full densities are the limiting finite-temperature
    # ensembles. Avoid an unbounded root search at the filling endpoints.
    num_filled_states == 0 && return -Inf
    num_filled_states == num_states && return Inf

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

function get_num_gridpoints(grid::ParallelogramGrid)
    return length(grid.grid_k_points)
end

function get_num_gridpoints(grid::TriangularGrid)
   return length(grid.grid_k_points) 
end

function get_num_gridpoints(grid::CutoffGrid)
    return length(grid.grid_k_points)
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

_momentum_cell_volume(grid::ParallelogramGrid) = abs(det(hcat(grid.grid_basis...)))

function _momentum_cell_volume(grid::TriangularGrid)
    isfinite(grid.k_spacing) && grid.k_spacing > 0 || throw(ArgumentError("Momentum spacing must be finite and positive."))
    return sqrt(3)/2 * grid.k_spacing^2
end

_momentum_cell_volume(grid::MomentumGrid) = throw(ArgumentError("Momentum integration weights are not defined for $(typeof(grid))."))

function get_momentum_weight(grid::MomentumGrid{D}) where D
    cell_volume = _momentum_cell_volume(grid)
    normalization = if grid.domain isa ContinuumDomain
        (2pi)^D
    elseif grid.domain isa LatticeBZ
        abs(det(hcat(grid.domain.reciprocal_basis...)))
    else
        throw(ArgumentError("Unknown momentum-domain normalization."))
    end
    isfinite(cell_volume) && cell_volume > 0 || throw(ArgumentError("Momentum cells must have finite positive volume."))
    isfinite(normalization) && normalization > 0 || throw(ArgumentError("Momentum-domain normalization must be finite and positive."))
    return cell_volume / normalization
end

function permutation_tensor(iperm::Index, inew::Index, perm::Vector{Int})
    result = ITensor(inew, iperm)
    for (newpos, oldpos) in enumerate(perm)
        result[inew => newpos, iperm => oldpos] = 1.0
    end

    return result
end

function multiply_full_tensors(
    settings::ProblemSettings,
    T1::FullTensor{N},
    T2::FullTensor{N}
) where {N}
    @unpack iorbs = settings

    length(T1.tensors) == length(T2.tensors) ||
        throw(DimensionMismatch("FullTensors must have the same number of momentum blocks"))

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)
    orb_inds_pp = map(prime, orb_inds_p)

    result_tensors = map(T1.tensors, T2.tensors) do T1_k, T2_k
        T1_swapped = swapinds(T1_k, orb_inds_p, orb_inds_pp)
        T2_swapped = swapinds(T2_k, orb_inds, orb_inds_pp)

        T1_swapped * T2_swapped
    end

    return FullTensor{N}(
        tensors = result_tensors
    )
end

function trace_full_tensor(
    settings::ProblemSettings,
    T::FullTensor
)
    @unpack iorbs = settings

    orb_inds = Tuple(values(iorbs))

    return sum(T.tensors) do T_k
        orb_traced = T_k
        for iorb in orb_inds
            orb_traced *= delta(iorb, prime(iorb))
        end

        scalar(orb_traced)
    end
end

function dag_full_tensor(
    settings::ProblemSettings,
    T::FullTensor{N}
) where {N}
    @unpack iorbs = settings

    orb_inds = Tuple(values(iorbs))
    orb_inds_p = map(prime, orb_inds)

    result_tensors = map(T.tensors) do T_k
        swapped = swapinds(T_k, orb_inds, orb_inds_p)
        conj(swapped)
    end

    return FullTensor{N}(
        tensors = result_tensors
    )
end

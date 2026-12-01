using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock: memoize_dict!, memoize_field!, HFProblem, MomentumStructure

function _diagonalize_noninteracting_at_k(
    problem::HFProblem{D, N}, ik_vals::NTuple{N, Int}
) where {D, N}
    grid = problem.settings.momentum_grid
    for (block_index, (indices, _)) in enumerate(get_momentum_gridpoints(grid))
        indices == ik_vals || continue
        rows = Tuple(values(problem.settings.iorbs))
        band = Index(prod(dim, rows), "band")
        return _diagonalize_operator_block(problem.hamiltonian.tensors[block_index], rows, band)
    end
    throw(BoundsError(grid, ik_vals))
end

compute_noninteracting_spectrum_at_k(problem::HFProblem, ik_vals::Tuple) =
    first(_diagonalize_noninteracting_at_k(problem, ik_vals))

compute_noninteracting_state_at_k(problem::HFProblem, ik_vals::Tuple) =
    last(_diagonalize_noninteracting_at_k(problem, ik_vals))

function get_noninteracting_spectrum_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    result = memoize_dict!(problem.cache, :noninteracting_spectrum_at_k, ik_vals) do
        spectrum = compute_noninteracting_spectrum_at_k(problem, ik_vals)
        return spectrum
    end
    return result
end

function get_noninteracting_state_at_k(problem::HFProblem, ik_vals::NTuple{dim, Int}) where dim
    result = memoize_dict!(problem.cache, :noninteracting_state_at_k, ik_vals) do
        state = compute_noninteracting_state_at_k(problem, ik_vals)
        return state
    end
    return result
end

# Diagonalize uniform Hamiltonian blocks with sorted energies and a shared band index.
function diagonalize_hamiltonian(
    problem::HFProblem{D, N},
    H::FullTensor{N}; ishermitian::Bool=true
) where {D, N}
    @unpack iorbs = problem.settings

    orb_inds = Tuple(values(iorbs))

    nk = length(H.tensors)

    energies = Vector{Vector{Float64}}(undef, nk)
    wavefunctions = Vector{ITensor}(undef, nk)

    # Uniform momentum blocks all have the same Hilbert-space dimension.
    Nband = prod(dim, orb_inds)

    # Use the same band index for every momentum block.
    iband = Index(Nband, "band")

    for ik in eachindex(H.tensors)
        energies[ik],wavefunctions[ik] = _diagonalize_operator_block(
            H.tensors[ik],orb_inds,iband;ishermitian)
    end

    return energies, wavefunctions
end

# A uniform problem has no ordering vectors with which to define folded blocks.
function _fetch_folded(problem::HFProblem, folded::Union{Bool, Nothing})
    has_folding = problem.momentum_structure isa FoldedMomentum
    fetch_folded = folded === nothing ? has_folding : folded
    fetch_folded && !has_folding && throw(ArgumentError(
        "folded=true requires a problem with FoldedMomentum and ordering vectors."))
    return fetch_folded
end

function get_noninteracting_bands(
    problem::HFProblem; folded::Union{Bool, Nothing}=nothing
)
    fetch_folded = _fetch_folded(problem, folded)
    field = fetch_folded ? :folded_noninteracting_bands : :noninteracting_bands
    return memoize_field!(problem.cache, field) do
        if fetch_folded
            energies, states, _ = diagonalize_folded_hamiltonian(
                problem, fold_full_tensor(problem, problem.hamiltonian))
            return energies, states
        end
        return diagonalize_hamiltonian(problem, problem.hamiltonian)
    end
end

function get_noninteracting_state(
    problem::HFProblem;
    filling_frac::Union{Real, Nothing}=nothing, μ0::Union{Real, Nothing}=nothing,
    temperature::Union{Real, Nothing}=nothing, folded::Union{Bool, Nothing}=nothing
)
    (filling_frac === nothing) != (μ0 === nothing) ||
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ0`."))
    fetch_folded = _fetch_folded(problem, folded)
    energies, eigenwavefunctions = get_noninteracting_bands(problem; folded=fetch_folded)
    T = something(temperature, 0.001)
    μ = if filling_frac === nothing
        μ0
    else
        states_per_k = prod(dim, values(problem.settings.iorbs))
        num_filled_states = filling_frac * get_num_gridpoints(problem.settings.momentum_grid) * states_per_k
        find_μ(energies, num_filled_states; T=T)
    end
    occupations = [n_F.(block_energies, μ, T) for block_energies in energies]
    return construct_density_matrix_tensor(problem, eigenwavefunctions, occupations; folded=fetch_folded)
end

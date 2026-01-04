using ITensors, Parameters, Distances
using ..BandHartreeFock: CentralPotential
using .Utils

# TODO: fix assumption of hartree term canceling
function iterate_ρ_tens(
    fock_tens::ITensor, problem::HFProblem;
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing
)
    @unpack ikx, iky, ikz, iorbs = problem.settings

    energies, eigenwavefunctions = diagonalize_hamiltonian(problem.hamiltonian - fock_tens, problem.settings)

    # If filling_frac is nothing, then chemical potential was fixed by the parent caller
    if filling_frac === nothing
        μ = μ0
    else
        states_per_k = prod(dim, values(iorbs))
        num_filled_states = filling_frac * states_per_k * dim(ikx) * dim(iky) * dim(ikz)
        μ = find_μ(energies, num_filled_states, T=0.001)
    end
    
    mixings = map(x -> n_F(x, μ, 0.001), energies)
    ρ_tens = construct_density_matrix_tensor(eigenwavefunctions, mixings, problem.settings)

    return ρ_tens
end

"""
Settings for an instance of a solver using the naive self-consistent Fock method

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `ρ0::ITensor`: (Optional) Initial density matrix to start iteration.
    If omitted, then the noninteracting ground state is used.
- `filling_frac::Real`: The fraction of total electron states that are occupied.
    Exactly one of `filling_frac`, `μ` should be specified.
- `μ::Real`: The chemical potential that the system is held at.
    Exactly one of `filling_frac`, `μ` should be specified.
- `termwise_tol::Real`: (Optional) If the error in Frobenius norm between iterations
    per ``k``-space point drops below this value, then computation exits early.
    Defaults to `1e-9`.
- `max_iter::Int64`: (Optional) Maximum number of iterations to run before returning.
    Defaults to `60``.
- `mix_frac::Real`: (Optional) The linear mixing coefficient used to mix together the
    old `ρ_old` and the diagonalized `ρ_HF` to obtain `ρ_new` at each iteration. A value
    of `0.0` is the same as `ρ_new = ρ_old` and a value of `1.0` is the same as `ρ_new = ρ_HF`.
    Defaults to `0.1`.

# `ρ0` Indices
- `ikx`, `iky`, `ikz`: Crystal momentum
- `iorbs...`: Problem-specified orbital indices

`ρ0` has indices `(ikx, iky, ikz, iorbs..., iorbs...')`
The two sets of orbital indices form the rows and columns of the density matrix at each ``k`` point.
"""
@with_kw struct NaiveSCF <: HFMethod
    ρ0::Union{ITensor, Nothing} = nothing
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Real = 1e-9
    max_iter::Int64 = 60
    mix_frac::Real = 0.1
end

function naive_SCF(
    problem::HFProblem{P}, method::NaiveSCF
) where P <: CentralPotential
    @unpack ρ0, filling_frac, μ, termwise_tol, max_iter, mix_frac = method
    @unpack iorbs, ikx, iky, ikz = problem.settings

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    if ρ0 === nothing
        energies, wv = get_noninteracting_bands(problem)

        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * states_per_k
            μ = find_μ(energies, num_filled_states, T=0.001)
        end

        mixings = map(x -> n_F(x, μ, 0.001), energies)
        ρ0 = construct_density_matrix_tensor(wv, mixings, problem.settings)
    end

    ρ = ρ0
    N_entries = dim(ρ)
	counter = 0
    error = Inf
	while error > termwise_tol * N_entries
		F_tens = central_potential_fock_tensor(problem.interaction, ρ, problem.settings)
        ρ_old = ρ
        
        ρ_new = iterate_ρ_tens(F_tens, problem; filling_frac = filling_frac, μ0 = μ)
        ρ = mix_frac * ρ_new + (1 - mix_frac) * ρ_old
        error = norm(ρ_new - ρ_old)
        counter += 1
        println("Iteration $counter: ϵ = $error")
		if counter == max_iter 
            break
        end	
	end

    F_final = central_potential_fock_tensor(problem.interaction, ρ, problem.settings)

    return ρ, F_final
end

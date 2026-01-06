using ..BandHartreeFock: HFProblem, memoize_dict!, NoPotential
using .Utils: get_noninteracting_bands

function get_interacting_state(problem::HFProblem{P}, solver_settings::SolverSettings) where P <: NoPotential
    state = memoize_dict!(problem.cache, :interacting_state, solver_settings.key) do 
        energies, wv = get_interacting_bands(problem, solver_settings)
        @unpack filling_frac, μ = solver_settings.method
        @unpack iorbs, ikx, iky, ikz = problem.settings

        # Enforce that exactly one of filling_frac or μ is specified
        if (filling_frac === nothing) == (μ === nothing)
            throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
        end


        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * states_per_k
            μ = find_μ(energies, num_filled_states, T=0.001)
        end

        mixings = map(x -> n_F(x, μ, 0.001), energies)
        ρ = construct_density_matrix_tensor(wv, mixings, problem.settings)

        return ρ
    end
    return state
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{NaiveSCF})
    state = memoize_dict!(problem.cache, :interacting_state, solver_settings.key) do
        println("No cache found, recomputing...")
        state = naive_SCF(problem, solver_settings.method)
        return state
    end

    return state
end

function get_interacting_bands(problem::HFProblem{P}, solver_settings::SolverSettings) where P <: NoPotential
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do 
        bands = get_noninteracting_bands(problem)
        return bands
    end
    return bands
end

function get_interacting_bands(problem::HFProblem{P}, solver_settings::SolverSettings) where P <: CentralPotential
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do
        ρ = get_interacting_state(problem, solver_settings)
		F_tens = compute_fock_tensor(problem, ρ)
        H_tens = compute_hartree_tensor(problem, ρ)

        bands = diagonalize_hamiltonian(problem.hamiltonian + H_tens - F_tens, problem.settings)
        return bands
    end
    return bands
end
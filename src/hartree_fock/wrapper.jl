using ..BandHartreeFock: HFProblem, memoize_dict!, NoInteraction
using .Utils
using .Utils: get_noninteracting_bands
using .OrderParameters

function get_interacting_state(problem::HFProblem{D, N, MG, P}, solver_settings::SolverSettings) where
    {D, N, MG <: MomentumGrid{D}, P <: NoInteraction}
    state = memoize_dict!(problem.cache, :interacting_state, solver_settings.key) do 
        energies, wv = get_interacting_bands(problem, solver_settings)
        @unpack filling_frac, μ = solver_settings.method
        @unpack momentum_grid, iorbs = problem.settings
        momentum_indices = get_momentum_indices(momentum_grid)

        # Enforce that exactly one of filling_frac or μ is specified
        if (filling_frac === nothing) == (μ === nothing)
            throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
        end

        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_gridpoints = mapreduce(dim, *, momentum_indices)
            num_filled_states = filling_frac * num_gridpoints * states_per_k
            μ = find_μ(energies, num_filled_states, T=0.001)
        end

        mixings = map(x -> n_F(x, μ, 0.001), energies)
        ρ = construct_density_matrix_tensor(problem, wv, mixings)

        return ρ
    end
    return state
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{NaiveSCF};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        println("No cache found, recomputing...")
        result = naive_SCF(
            problem, solver_settings.method;
            store_ρs = store_ρs,
            store_order_params = store_order_params,
            logging = logging
        )
        return result
    end

    return result
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{ODAMethod};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        println("No cache found, recomputing...")
        result = run_ODA(
            problem, solver_settings.method;
            store_ρs = store_ρs,
            store_order_params = store_order_params,
            logging = logging
        )
        return result
    end

    return result
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{DIISMethod};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        println("No cache found, recomputing...")
        result = run_DIIS(
            problem, solver_settings.method;
            store_ρs = store_ρs,
            store_order_params = store_order_params,
            logging = logging
        )
        return result
    end

    return result
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{FetchPreload};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        println("No cache found, recomputing...")
        
        throw(ErrorException("No cache entry found with method FetchPreload"))
    end

    return result
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{NaiveSCF})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{ODAMethod})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{DIISMethod})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{FetchPreload})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_bands(problem::HFProblem{D, N, MG, P}, solver_settings::SolverSettings) where
    {D, N, MG <: MomentumGrid{D}, P <: NoInteraction}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do 
        bands = get_noninteracting_bands(problem)
        return bands
    end
    return bands
end

function get_interacting_bands(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do
        @unpack momentum_grid, iorbs = problem.settings
        momentum_indices = get_momentum_indices(momentum_grid)
        
        ρ = get_interacting_state(problem, solver_settings)

        noninteracting_energy_terms = ρ * mapreduce(i -> delta(i, i'), *, values(iorbs))
        noninteracting_energy = sum(noninteracting_energy_terms)

        # TODO: finish
    end
end

function get_interacting_bands(
    problem::HFProblem{D, N, MG, P, HT, MS}, solver_settings::SolverSettings
) where {
    D, N,
    MG <: MomentumGrid{D}, P <: Union{CentralInteraction, MomentumConservingInteraction},
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do
        @unpack momentum_grid, iorbs = problem.settings

        ρ = get_interacting_state(problem, solver_settings)
		
        H_tens = compute_hartree_tensor(problem, ρ)
		F_tens = compute_fock_tensor(problem, ρ)

        energies, eigenwavefunctions = diagonalize_hamiltonian(problem, problem.hamiltonian + H_tens - F_tens)

        return energies, eigenwavefunctions
    end
    return bands
end

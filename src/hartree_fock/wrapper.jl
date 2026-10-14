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

        # Enforce that exactly one of filling_frac or μ is specified
        if (filling_frac === nothing) == (μ === nothing)
            throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
        end

        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_gridpoints = get_num_gridpoints(momentum_grid)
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
    problem::HFProblem, solver_settings::SolverSettings{<:NaiveSCF};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        logging && println("No cache found, recomputing...")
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
    problem::HFProblem, solver_settings::SolverSettings{<:ODAMethod};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true,
    failure_snapshot::Union{Nothing,AbstractString}=nothing
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        logging && println("No cache found, recomputing...")
        result = run_ODA(
            problem, solver_settings.method;
            store_ρs = store_ρs,
            store_order_params = store_order_params,
            logging = logging,
            failure_snapshot
        )
        return result
    end

    return result
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{<:DIISMethod};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true,
    validate_densities::Bool=false,
    failure_snapshot::Union{Nothing,AbstractString}=nothing
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        logging && println("No cache found, recomputing...")
        result = run_DIIS(
            problem, solver_settings.method;
            store_ρs = store_ρs,
            store_order_params = store_order_params,
            logging = logging,
            validate_densities, failure_snapshot
        )
        return result
    end

    return result
end

function get_interacting_result(
    problem::HFProblem, solver_settings::SolverSettings{<:FetchPreload};
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    result = memoize_dict!(problem.cache, :interacting_result, solver_settings.key) do
        logging && println("No cache found, recomputing...")
        
        throw(ErrorException("No cache entry found with method FetchPreload"))
    end

    return result
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{<:NaiveSCF})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{<:ODAMethod})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{<:DIISMethod})
    result = get_interacting_result(problem, solver_settings)

    return result.ρ_final
end

function get_interacting_state(problem::HFProblem, solver_settings::SolverSettings{<:FetchPreload})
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
    MG <: MomentumGrid{D}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do
        ρ = get_interacting_state(problem, solver_settings)

        H_tens = compute_hartree_tensor(problem, ρ)
        F_tens = compute_fock_tensor(problem, ρ)

        #
        # The bare Hamiltonian is stored in the original momentum
        # representation, so first convert it to the local folded-block
        # representation.
        #
        folded_H0 = fold_full_tensor(
            problem,
            problem.hamiltonian
        )

        HF_hamiltonian = Utils._assemble_mean_field(problem, folded_H0, H_tens, F_tens)

        #
        # diagonalize_folded_hamiltonian additionally returns the local
        # band Index for each block. Keep that internal so this method has
        # the same two-return-value API as the UniformMomentum version.
        #
        energies, eigenwavefunctions, _ = diagonalize_folded_hamiltonian(
            problem,
            HF_hamiltonian
        )

        return energies, eigenwavefunctions
    end

    return bands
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

        HF_hamiltonian = Utils._assemble_mean_field(problem, problem.hamiltonian, H_tens, F_tens)
        energies, eigenwavefunctions = diagonalize_hamiltonian(problem, HF_hamiltonian)

        return energies, eigenwavefunctions
    end
    return bands
end

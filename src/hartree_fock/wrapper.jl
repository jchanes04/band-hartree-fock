using ..BandHartreeFock: HFProblem, memoize_dict!, NoInteraction
using .Utils: get_noninteracting_bands

function get_interacting_state(problem::HFProblem{D, MG, P}, solver_settings::SolverSettings) where
    {D, MG <: MomentumGrid{D}, P <: NoInteraction}
    state = memoize_dict!(problem.cache, :interacting_state, solver_settings.key) do 
        energies, wv = get_interacting_bands(problem, solver_settings)
        @unpack filling_frac, μ = solver_settings.method
        @unpack momentum_indices, iorbs = problem.settings
        ikμ1, ikμ2, ikμ3 = momentum_indices

        # Enforce that exactly one of filling_frac or μ is specified
        if (filling_frac === nothing) == (μ === nothing)
            throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
        end


        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_filled_states = filling_frac * dim(ikμ1) * dim(ikμ2) * dim(ikμ3) * states_per_k
            μ = find_μ(energies, num_filled_states, T=0.001)
        end

        mixings = map(x -> n_F(x, μ, 0.001), energies)
        ρ = construct_density_matrix_tensor(problem, wv, mixings)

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

function get_interacting_bands(problem::HFProblem{D, MG, P}, solver_settings::SolverSettings) where
    {D, MG <: MomentumGrid{D}, P <: NoInteraction}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do 
        bands = get_noninteracting_bands(problem)
        return bands
    end
    return bands
end

function get_interacting_bands(problem::HFProblem{D, MG, P, HT, MS}, solver_settings::SolverSettings) where
    {D, MG <: MomentumGrid{D}, P <: CentralInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    bands = memoize_dict!(problem.cache, :interacting_bands, solver_settings.key) do
        @unpack momentum_indices, = problem.settings
        ikμ1, ikμ2, ikμ3 = momentum_indices

        ρ = get_interacting_state(problem, solver_settings)
		F_tens = compute_fock_tensor(problem, ρ)
        H_tens = compute_hartree_tensor(problem, ρ)

        hamiltonian_relabled = replaceinds(problem.hamiltonian, (ikμ1, ikμ2, ikμ3), (ikμ1'', ikμ2'', ikμ3''))

        diagonalize_k_tens = ITensor(
            ikμ1, ikμ2, ikμ3,
            ikμ1', ikμ2', ikμ3',
            ikμ1'', ikμ2'', ikμ3''
        )
        for ikμ1_val in eachval(ikμ1),
            ikμ2_val in eachval(ikμ2),
            ikμ3_val in eachval(ikμ3)
            diagonalize_k_tens += onehots(
                (
                    ikμ1, ikμ2, ikμ3,
                    ikμ1', ikμ2', ikμ3',
                    ikμ1'', ikμ2'', ikμ3''
                ),
                (
                    ikμ1_val, ikμ2_val, ikμ3_val,
                    ikμ1_val, ikμ2_val, ikμ3_val,
                    ikμ1_val, ikμ2_val, ikμ3_val
                )
            )
        end

        diagonalized_hamiltonian = hamiltonian_relabled * diagonalize_k_tens

        unfolded_hartree = unfold_HF_tensor(problem, H_tens)
        unfolded_fock = unfold_HF_tensor(problem, F_tens)

        bands = diagonalize_unfolded_hamiltonian(problem, diagonalized_hamiltonian + unfolded_hartree - unfolded_fock)
        return bands
    end
    return bands
end
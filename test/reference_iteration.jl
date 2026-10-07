# Compute independent dense commutators in each physical operator block.
function reference_residual(hamiltonian::R, ρ::R) where {R <: BHF.AbstractFullTensor}
    blocks = [begin
        irows = U._operator_row_inds(HF_block)
        row_dims = map(dim, irows)
        HF_matrix = U._operator_matrix(HF_block, irows)
        ρ_matrix = U._operator_matrix(ρ_block, irows)
        commutator = HF_matrix * ρ_matrix - ρ_matrix * HF_matrix
        ITensor(reshape(commutator, row_dims..., row_dims...), irows..., prime.(irows)...)
    end for (HF_block, ρ_block) in zip(hamiltonian.tensors, ρ.tensors)]
    return R(tensors = blocks)
end

# Form Pulay overlaps from dense matrix products independently of packed vector dot products.
function reference_gram(residuals::AbstractVector{<:BHF.AbstractFullTensor})
    return [sum(zip(left.tensors, right.tensors)) do (left_block, right_block)
        irows = U._operator_row_inds(left_block)
        real(tr(U._operator_matrix(left_block, irows)' * U._operator_matrix(right_block, irows)))
    end for left in residuals, right in residuals]
end

# Recompute interactions and the full Pulay system to check optimized iteration caches.
function reference_iteration(
    problem::HFProblem, initial::AbstractVector{<:BHF.AbstractFullTensor}, steps::Integer;
    solver::Symbol, mixing::Real = 0.6, fixed_mu::Bool = false,
    projection::Function = identity, temperature::Union{Real, Function} = 0.12
)
    ρ = last(initial)
    ρ_history = copy(initial)
    trajectory = [ρ]
    errors = Float64[]
    H0 = bare_hamiltonian(problem)
    filling_frac = fixed_mu ? nothing : 0.5
    μ = fixed_mu ? 1.0 : nothing

    for iteration in 1:steps
        T = temperature isa Real ? temperature : temperature(iteration)
        delta = problem.reference_density === nothing ? ρ : ρ - problem.cache.prepared_reference
        hartree, fock = reference_interactions(problem, delta)
        HF_hamiltonian = H0 + hartree - fock
        new_ρ = HF._density_from_hamiltonian(problem, HF_hamiltonian; filling_frac, μ0 = μ, temperature = T)
        target = projection === identity ? new_ρ : projection(deepcopy(new_ρ))
        solver == :DIIS || push!(errors, residual_rms(target - ρ))

        if solver == :DIIS
            hamiltonians = [begin
                delta = problem.reference_density === nothing ? historical_ρ : historical_ρ - problem.cache.prepared_reference
                hartree, fock = reference_interactions(problem, delta)
                H0 + hartree - fock
            end for historical_ρ in ρ_history]
            residuals = [begin
                thermal_ρ = HF._density_from_hamiltonian(
                    problem, hamiltonian; filling_frac, μ0 = μ, temperature = T
                )
                projected_ρ = projection === identity ? thermal_ρ : projection(deepcopy(thermal_ρ))
                projected_ρ - historical_ρ
            end for (hamiltonian, historical_ρ) in zip(hamiltonians, ρ_history)]
            history_length = length(ρ_history)
            gram_mat = reference_gram(residuals)
            system = [gram_mat -ones(history_length); -ones(1, history_length) 0.0]
            coefficients = (system\[zeros(history_length); -1.0])[1:history_length]
            extrapolated = sum(coefficient * hamiltonian for (coefficient, hamiltonian) in zip(coefficients, hamiltonians))
            new_ρ = HF._density_from_hamiltonian(problem, extrapolated; filling_frac, μ0 = μ, temperature = T)
            ρ = projection === identity ? new_ρ : projection(deepcopy(new_ρ))
            popfirst!(ρ_history)
            push!(ρ_history, ρ)
            # DIIS records the residual of the accepted state at the update temperature.
            target = reference_target(problem, ρ; filling_frac, μ, temperature = T)
            target = projection === identity ? target : projection(deepcopy(target))
            push!(errors, residual_rms(target - ρ))
        elseif solver == :ODA
            # Quadratic damping is tested separately; here freshly contracted responses check cache reuse.
            step = HF._oda_step(problem, ρ, new_ρ, HF_hamiltonian; temperature = T, μ)
            ρ = projection === identity ? step.rho : projection(deepcopy(step.rho))
        else
            mixed_ρ = ρ + mixing * (new_ρ - ρ)
            ρ = projection === identity ? mixed_ρ : projection(deepcopy(mixed_ρ))
        end
        push!(trajectory, ρ)
    end
    return trajectory, errors
end

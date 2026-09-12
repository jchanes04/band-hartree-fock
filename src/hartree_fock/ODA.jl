using ITensors, Parameters, Distances
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, OrderParameter
using .Utils
using .OrderParameters

function iterate_ρ_tens_oda(
    folded_H0::ITensor, hartree_tens::ITensor, fock_tens::ITensor, problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    folding_tens = get_folding_tensor(problem)

    HF_hamiltonian = folded_H0 + hartree_tens - fock_tens

    energies, eigenwavefunctions = diagonalize_folded_hamiltonian(problem, HF_hamiltonian)

    if temperature === nothing
        T = 0.001
    else
        T = temperature
    end

    # Need to get rid of states at unallowed (ikr, ifold) combinations
    folded_energies = energies * folding_tens

    # If filling_frac is nothing, then chemical potential was fixed by the parent caller
    if filling_frac === nothing
        μ = μ0
    else
        states_per_k = prod(dim, values(iorbs))
        # Fill based on number of true gridded momentum states
        num_gridpoints = mapreduce(dim, *, momentum_indices)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        
        μ = find_μ(folded_energies, num_filled_states, T=T)
    end

    folded_mixings = map(x -> n_F(x, μ, T), folded_energies)
    mixings = folded_mixings * folding_tens

    ρ_tens = construct_folded_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_tens, HF_hamiltonian
end

function iterate_ρ_tens_oda(
    hartree_tens::ITensor, fock_tens::ITensor, problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    HF_hamiltonian = problem.hamiltonian + hartree_tens - fock_tens

    energies, eigenwavefunctions = diagonalize_hamiltonian(problem, HF_hamiltonian)

    if temperature === nothing
        T = 0.001
    else
        T = temperature
    end

    # If filling_frac is nothing, then chemical potential was fixed by the parent caller
    if filling_frac === nothing
        μ = μ0
    else
        states_per_k = prod(dim, values(iorbs))
        num_gridpoints = mapreduce(dim, *, momentum_indices)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        μ = find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(x -> n_F(x, μ, T), energies)

    ρ_tens = construct_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_tens, HF_hamiltonian
end

function mix_ρ_oda(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_old::ITensor, ρ_new::ITensor, HF_hamiltonian::ITensor) where
    {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    Δρ = ρ_new - ρ_old
    Δρ_H_tens = compute_hartree_tensor(problem, Δρ)
    Δρ_F_tens = compute_fock_tensor(problem, Δρ)
    
    Δρ_HF_interacting = Δρ_H_tens - Δρ_F_tens
    linear_term = trace_full_tensor(
        problem.settings,
        multiply_full_tensors(
            problem.settings,
            Δρ,
            HF_hamiltonian
        )
    )

    quadratic_term = trace_full_tensor(
        problem.settings,
        multiply_full_tensors(
            problem.settings,
            Δρ,
            Δρ_HF_interacting
        )
    )

    mix_frac = real(-quadratic_term / linear_term)
    if real(linear_term) < 0 && real(quadratic_term) > 0 && mix_frac < 1
        return mix_frac * ρ_new + (1 - mix_frac) * ρ_old
    else
        return ρ_new
    end
end

function mix_ρ_oda(problem::HFProblem{D, N, MG, P, HT, MS}, ρ_old::ITensor, ρ_new::ITensor, HF_hamiltonian::ITensor) where
    {D, N, N_fold, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    _, ifold = get_folding_indices(problem)
    
    Δρ = ρ_new - ρ_old
    Δρ_H_tens = compute_hartree_tensor(problem, Δρ)
    Δρ_F_tens = compute_fock_tensor(problem, Δρ)
    
    Δρ_HF_interacting = Δρ_H_tens - Δρ_F_tens
    linear_term = trace_full_folded_tensor(
        problem.settings,
        ifold,
        multiply_full_folded_tensors(
            problem,
            Δρ,
            HF_hamiltonian
        )
    )

    quadratic_term = trace_full_folded_tensor(
        problem.settings,
        ifold,
        multiply_full_folded_tensors(
            problem,
            Δρ,
            Δρ_HF_interacting
        )
    )

    mix_frac = real(-quadratic_term / linear_term)
    if real(linear_term) < 0 && real(quadratic_term) > 0 && mix_frac < 1
        return mix_frac * ρ_new + (1 - mix_frac) * ρ_old
    else
        return ρ_new
    end
end

"""
Settings for an instance of a solver using the Optimal Damping Algorithm (ODA) method

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `ρ0::ITensor`: (Optional) Initial density matrix to start iteration.
    If omitted, then the noninteracting ground state is used.
- `filling_frac::Real`: The fraction of total electron states that are occupied.
    Exactly one of `filling_frac`, `μ` should be specified.
- `μ::Real`: The chemical potential that the system is held at.
    Exactly one of `filling_frac`, `μ` should be specified.
- `preload_history::AbstractVector{ITensor}`: The starting history that is used for the DIIS algorithm. Typically, a few iterations of ODA or SCF are used to populate the history before starting DIIS.
- `termwise_tol::Real`: (Optional) If the error in Frobenius norm between iterations
    per ``k``-space point drops below this value, then computation exits early.
    Defaults to `1e-9`.
- `max_iter::Int64`: (Optional) Maximum number of iterations to run before returning.
    Defaults to `60``.
- `temperature::Union{Real, Function}`: (Optional) The temperature to use for determining filling of states during iteration. If specified, it can be a real number to remain fixed across all iterations, or a function to allow for varying temperature across iterations (simulated annealing). The function should take in the number of iterations as an integer and return the temperature value.
- `projection::Function`: (Optional) A projection function which post-processes the tensor obtained at each iteration step. If specified, it should take an ITensor with full/full-folded indices as input and return an ITensor with full/full-folded indices.

# `ρ0` Indices
`ρ0` must have full/full-folded indices. A folded-momentum problem will accept a `ρ0` with full indices and convert it into a tensor with full-folded indices which is diagonal in the folding index (no mixing between momentum gridpoints).
"""
@with_kw struct ODAMethod <: HFMethod
    ρ0::Union{ITensor, Nothing} = nothing
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Real = 1e-9
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::Function = x -> x
end

function run_ODA(
    problem::HFProblem{D, N, MG, P, HT, MS}, method::ODAMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack ρ0,
        filling_frac,
        μ,
        termwise_tol,
        max_iter,
        temperature,
        projection = method
    @unpack momentum_grid, iorbs = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    if ρ0 === nothing
        if logging
            println("Finding ground state ρ...")
        end
        energies, wv = get_noninteracting_bands(problem)

        if temperature === nothing
            T = 0.001
        elseif temperature isa Real
            T = temperature
        else
            T = temperature(1)
        end

        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_gridpoints = mapreduce(x -> dim(x), *, momentum_indices)
            num_filled_states = filling_frac * num_gridpoints * states_per_k
            μ = find_μ(energies, num_filled_states; T=T)
        end

        mixings = map(x -> n_F(x, μ, T), energies)
        if logging
            println("Mixings found, constructing initial ρ...")
        end
        ρ0 = construct_density_matrix_tensor(problem, wv, mixings)
        if logging
            println("Initial ρ constructed!")
        end
    end

    if store_ρs === true
        save_ρs = true
        save_ρ_points = nothing
        ρ_trace = Vector{Union{ITensor, Nothing}}(nothing, max_iter + 1)
    elseif store_ρs !== false && store_ρs !== 0
        save_ρs = true
        save_ρ_points = round.(Int, LinRange(1, max_iter, store_ρs))
        ρ_trace = Vector{Union{ITensor, Nothing}}(nothing, store_ρs)
    else
        save_ρs = false
        ρ_trace = nothing
    end

    if store_order_params === nothing
        order_param_vals = nothing
        order_param_vec = nothing
        save_order_params = false
    elseif store_order_params isa Tuple
        save_order_params = true
        save_order_param_points = round.(Int, LinRange(1, max_iter, store_order_params[2]))
        order_param_vals = Array{Union{ComplexF64, Nothing}}(nothing, (length(store_order_params[1]), store_order_params[2]))
        order_param_vec = collect(store_order_params[1])
    else
        save_order_params = true
        save_order_param_points = nothing
        order_param_vals = Array{Union{ComplexF64, Nothing}}(nothing, (length(store_order_params), max_iter + 1))
        order_param_vec = collect(store_order_params)
    end

    if save_ρs
        ρ_trace[1] = ρ0
    end

    if save_order_params
        order_param_vals[:, 1] = map(op -> op(problem, ρ0), order_param_vec)
    end

    ρ = ρ0
    N_entries = dim(ρ)
	counter = 0
    termwise_error_list = Vector{Union{Float64, Nothing}}(nothing, max_iter)
    error = Inf
	while error > termwise_tol * N_entries
        H_tens = compute_hartree_tensor(problem, ρ)
		F_tens = compute_fock_tensor(problem, ρ)
        ρ_old = ρ
        
        if temperature === nothing
            T = 0.001
        elseif temperature isa Real
            T = temperature
        else
            T = temperature(counter + 1)
        end

        ρ_new, HF_hamiltonian = iterate_ρ_tens_oda(
            H_tens, F_tens, problem;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T
        )

        ρ_mixed = mix_ρ_oda(problem, ρ_old, ρ_new, HF_hamiltonian)

        ρ = projection(ρ_mixed)

        HF_energy_1 = trace_full_tensor(
            problem.settings,
            multiply_full_tensors(problem.settings, ρ, problem.hamiltonian)
        )
        HF_energy_2 = 0.5*trace_full_tensor(
            problem.settings,
            multiply_full_tensors(problem.settings, ρ, HF_hamiltonian)
        )
        HF_energy = HF_energy_1 + HF_energy_2

        counter += 1
        error = norm(ρ - ρ_old)
        termwise_error_list[counter] = error / N_entries
        if save_ρs && save_ρ_points === nothing
            ρ_trace[counter] = ρ
        elseif save_ρs && counter in save_ρ_points
            save_index = findfirst(==(counter), save_ρ_points)
            ρ_trace[save_index] = ρ
        end

        if save_order_params && (save_order_param_points === nothing || counter in save_order_param_points)
            if save_order_param_points === nothing
                save_index = counter
            else
                save_index = findfirst(==(counter), save_order_param_points)
            end

            order_param_vals[:, save_index] = map(op -> op(problem, ρ), order_param_vec)
        end

        if logging
            println("Iteration $counter: ϵ = $error")
        end
		if counter == max_iter 
            break
        end	
	end

    if save_ρs
        first_missing_ρ_index = findfirst(isnothing, ρ_trace)
        if first_missing_ρ_index !== nothing
            ρ_trace = ρ_trace[1:first_missing_ρ_index-1]
        end
    end

    if save_order_params
        first_missing_order_param_index = findfirst(isnothing, order_param_vals[1, :])
        if first_missing_order_param_index !== nothing
            order_param_vals = order_param_vals[:, 1:first_missing_order_param_index-1]
        end
    end

    first_missing_error_index = findfirst(isnothing, termwise_error_list)
    if first_missing_error_index !== nothing
        termwise_error_list = termwise_error_list[1:first_missing_error_index-1]
    end

    result = HFResult(
        ρ_final = ρ,
        converged = (counter == max_iter),
        preloaded = false,
        n_iter = counter,
        errors = termwise_error_list,
        energies = nothing,
        ρ_trace = ρ_trace,
        order_param_trace = order_param_vals,
        order_params = order_param_vec
    )

    return result
end

function run_ODA(
    problem::HFProblem{D, N, MG, P, HT, MS}, method::ODAMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
) where {D, N, N_fold, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    @unpack ρ0,
        filling_frac,
        μ,
        termwise_tol,
        max_iter,
        temperature,
        projection = method
    @unpack momentum_grid, iorbs = problem.settings
    iorbs_p = map(prime, iorbs)

    momentum_indices = get_momentum_indices(momentum_grid)
    ikr, ifold = get_folding_indices(problem)

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    if ρ0 === nothing
        if logging
            println("Finding ground state ρ...")
        end
        energies, wv = get_noninteracting_bands(problem)

        if temperature === nothing
            T = 0.001
        elseif temperature isa Real
            T = temperature
        else
            T = temperature(1)
        end

        if μ === nothing
            states_per_k = prod(dim, values(iorbs))
            num_gridpoints = mapreduce(x -> dim(x), *, momentum_indices)
            num_filled_states = filling_frac * num_gridpoints * states_per_k
            μ = find_μ(energies, num_filled_states; T=T)
        end

        mixings = map(x -> n_F(x, μ, T), energies)
        if logging
            println("Mixings found, constructing initial ρ...")
        end
        ρ0 = construct_density_matrix_tensor(problem, wv, mixings)
        if logging
            println("Initial ρ constructed!")
        end
    elseif hasinds(ρ0, momentum_indices..., iorbs..., iorbs_p...)
        folded_ρ0 = fold_full_tensor(problem, ρ0)
    elseif hasinds(ρ0, ikr, ifold, ifold', iorbs..., iorbs_p...)
        folded_ρ0 = ρ0
    else
        @show inds(ρ0)
        throw(ArgumentError("ρ0 has invalid indices. ρ0 should have either full indices or full folded indices."))
    end

    folded_H0 = fold_full_tensor(problem, problem.hamiltonian)

    if store_ρs === true
        save_ρs = true
        save_ρ_points = nothing
        ρ_trace = Vector{Union{ITensor, Nothing}}(nothing, max_iter + 1)
    elseif store_ρs !== false && store_ρs !== 0
        save_ρs = true
        save_ρ_points = round.(Int, LinRange(1, max_iter, store_ρs))
        ρ_trace = Vector{Union{ITensor, Nothing}}(nothing, store_ρs)
    else
        save_ρs = false
        ρ_trace = nothing
    end

    if store_order_params === nothing
        order_param_vals = nothing
        order_param_vec = nothing
        save_order_params = false
    elseif store_order_params isa Tuple
        save_order_params = true
        save_order_param_points = round.(Int, LinRange(1, max_iter, store_order_params[2]))
        order_param_vals = Array{Union{ComplexF64, Nothing}}(nothing, (length(store_order_params[1]), store_order_params[2]))
        order_param_vec = collect(store_order_params[1])
    else
        save_order_params = true
        save_order_param_points = nothing
        order_param_vals = Array{Union{ComplexF64, Nothing}}(nothing, (length(store_order_params), max_iter + 1))
        order_param_vec = collect(store_order_params)
    end

    if save_ρs
        ρ_trace[1] = ρ0
    end

    if save_order_params
        order_param_vals[:, 1] = map(op -> op(problem, ρ0), order_param_vec)
    end

    ρ = folded_ρ0
    N_entries = dim(ρ)
	counter = 0
    termwise_error_list = Vector{Union{Float64, Nothing}}(nothing, max_iter)
    error = Inf
	while error > termwise_tol * N_entries
        H_tens = compute_hartree_tensor(problem, ρ)
		F_tens = compute_fock_tensor(problem, ρ)
        ρ_old = ρ
        
        if temperature === nothing
            T = 0.001
        elseif temperature isa Real
            T = temperature
        else
            T = temperature(counter + 1)
        end

        ρ_new, HF_hamiltonian = iterate_ρ_tens_oda(
            folded_H0, H_tens, F_tens, problem;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T
        )

        ρ_mixed = mix_ρ_oda(problem, ρ_old, ρ_new, HF_hamiltonian)

        ρ = projection(ρ_mixed)

        HF_energy_1 = trace_full_folded_tensor(
            problem.settings,
            ifold,
            multiply_full_folded_tensors(problem, ρ, folded_H0)
        )
        HF_energy_2 = 0.5*trace_full_folded_tensor(
            problem.settings,
            ifold,
            multiply_full_folded_tensors(problem, ρ, HF_hamiltonian)
        )
        HF_energy = HF_energy_1 + HF_energy_2

        counter += 1
        error = norm(ρ - ρ_old)
        termwise_error_list[counter] = error / N_entries
        if save_ρs && save_ρ_points === nothing
            ρ_trace[counter] = ρ
        elseif save_ρs && counter in save_ρ_points
            save_index = findfirst(==(counter), save_ρ_points)
            ρ_trace[save_index] = ρ
        end

        if save_order_params && (save_order_param_points === nothing || counter in save_order_param_points)
            if save_order_param_points === nothing
                save_index = counter
            else
                save_index = findfirst(==(counter), save_order_param_points)
            end

            order_param_vals[:, save_index] = map(op -> op(problem, ρ), order_param_vec)
        end

        if logging
            println("Iteration $counter: ϵ = $error")
        end
		if counter == max_iter 
            break
        end	
	end

    if save_ρs
        first_missing_ρ_index = findfirst(isnothing, ρ_trace)
        if first_missing_ρ_index !== nothing
            ρ_trace = ρ_trace[1:first_missing_ρ_index-1]
        end
    end

    if save_order_params
        first_missing_order_param_index = findfirst(isnothing, order_param_vals[1, :])
        if first_missing_order_param_index !== nothing
            order_param_vals = order_param_vals[:, 1:first_missing_order_param_index-1]
        end
    end

    first_missing_error_index = findfirst(isnothing, termwise_error_list)
    if first_missing_error_index !== nothing
        termwise_error_list = termwise_error_list[1:first_missing_error_index-1]
    end

    result = HFResult(
        ρ_final = ρ,
        converged = (counter == max_iter),
        preloaded = false,
        n_iter = counter,
        errors = termwise_error_list,
        energies = nothing,
        ρ_trace = ρ_trace,
        order_param_trace = order_param_vals,
        order_params = order_param_vec
    )

    return result
end

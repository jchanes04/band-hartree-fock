using ITensors, Parameters, Distances
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, OrderParameter
using .Utils
using .OrderParameters

function iterate_ρ_tens_diis(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_history::Vector{ITensor},
    resid_history::Vector{ITensor},
    HF_hamiltonian_history::Vector{ITensor};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {D, N, N_fold, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)
    _, ifold = get_folding_indices(problem)
    folding_tens = get_folding_tensor(problem)

    history_length = length(ρ_history)

    pulay_system_mat = Matrix{ComplexF64}(undef, history_length+1, history_length+1)
    pulay_rhs = Vector{ComplexF64}(undef, history_length+1)

    for i in 1:history_length
        for j in i:history_length
            resid_1 = resid_history[i]
            resid_2 = resid_history[j]

            prod_tens = multiply_full_folded_tensors(
                problem,
                dag_full_folded_tensor(problem.settings, ifold, resid_1),
                resid_2
            )

            pulay_system_mat[i, j] = trace_full_folded_tensor(
                problem.settings,
                ifold,
                prod_tens
            )
            pulay_system_mat[j, i] = conj(pulay_system_mat[i, j])
        end
    end

    # @show pulay_system_mat

    for i in 1:history_length
        pulay_system_mat[i, end] = -1
        pulay_system_mat[end, i] = -1
        pulay_rhs[i] = 0 
    end

    pulay_system_mat[end, end] = 0
    pulay_rhs[end] = -1

    sol_vec = pulay_system_mat \ pulay_rhs
    coeffs = sol_vec[1:history_length]

    # @show coeffs



    HF_hamiltonian_new = ITensor(ComplexF64, inds(HF_hamiltonian_history[end])...)
    for i in 1:history_length
        HF_hamiltonian_new += coeffs[i] * HF_hamiltonian_history[i]
    end

    energies, eigenwavefunctions = diagonalize_folded_hamiltonian(problem, HF_hamiltonian_new)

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
        μ = find_μ(folded_energies, num_filled_states; T=T)
    end

    folded_mixings = map(x -> n_F(x, μ, T), folded_energies)
    mixings = folded_mixings * folding_tens

    ρ_new = construct_folded_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_new, HF_hamiltonian_new
end

function iterate_ρ_tens_diis(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_history::Vector{ITensor},
    resid_history::Vector{ITensor},
    HF_hamiltonian_history::Vector{ITensor};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {D, N, MG <: MomentumGrid{D}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: UniformMomentum}
    @unpack momentum_grid, iorbs = problem.settings
    momentum_indices = get_momentum_indices(momentum_grid)

    history_length = length(ρ_history)

    pulay_system_mat = Matrix{ComplexF64}(undef, history_length+1, history_length+1)
    pulay_rhs = Vector{ComplexF64}(undef, history_length+1)

    for i in 1:history_length
        for j in i:history_length
            resid_1 = resid_history[i]
            resid_2 = resid_history[j]

            prod_tens = multiply_full_tensors(
                problem.settings,
                dag_full_tensor(problem.settings, resid_1),
                resid_2
            )

            pulay_system_mat[i, j] = trace_full_tensor(
                problem.settings,
                prod_tens
            )
            pulay_system_mat[j, i] = conj(pulay_system_mat[i, j])
        end
    end

    # @show pulay_system_mat

    for i in 1:history_length
        pulay_system_mat[i, end] = -1
        pulay_system_mat[end, i] = -1
        pulay_rhs[i] = 0 
    end

    pulay_system_mat[end, end] = 0
    pulay_rhs[end] = -1

    sol_vec = pulay_system_mat \ pulay_rhs
    coeffs = sol_vec[1:history_length]

    # @show coeffs



    HF_hamiltonian_new = ITensor(ComplexF64, inds(HF_hamiltonian_history[end])...)
    for i in 1:history_length
        HF_hamiltonian_new += coeffs[i] * HF_hamiltonian_history[i]
    end

    energies, eigenwavefunctions = diagonalize_hamiltonian(problem, HF_hamiltonian_new)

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

    ρ_new = construct_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_new, HF_hamiltonian_new
end

"""
Settings for an instance of a solver using the Direct Inversion in the Iterative Subspace (DIIS) method

This struct has been defined to use keyword arguments in the constructor.

# Fields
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

# `preload_history` Indices
All elements of `preload_history` must have full/full-folded indices
"""
@with_kw struct DIISMethod <: HFMethod
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Real = 1e-9
    history_length::Int = 6
    preload_history::AbstractVector{ITensor}
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::Function = x -> x
end

function run_DIIS(
    problem::HFProblem, method::DIISMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    @unpack filling_frac,
        μ,
        termwise_tol,
        history_length,
        preload_history,
        max_iter,
        temperature,
        projection = method
    @unpack momentum_grid, iorbs = problem.settings

    momentum_indices = get_momentum_indices(momentum_grid)

    # Enforce that exactly one of filling_frac or μ is specified
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError("You must specify exactly one of `filling_frac` or `μ`."))
    end

    if length(preload_history) < history_length
        throw(ArgumentError("Too short of a history provided"))
    end

    ρ_history = Vector{ITensor}(undef, history_length)
    ρ_history[:] = preload_history[end-history_length+1:end]

    function compute_history_tensors(ρ::ITensor)
        H_tens = compute_hartree_tensor(problem, ρ)
		F_tens = compute_fock_tensor(problem, ρ)

        HF_hamiltonian = problem.hamiltonian + H_tens - F_tens

        prod_1 = multiply_full_tensors(
            problem.settings,
            HF_hamiltonian,
            ρ
        )
        prod_2 = multiply_full_tensors(
            problem.settings,
            ρ,
            HF_hamiltonian
        )

        return HF_hamiltonian, prod_1 - prod_2
    end

    # Store residual and HF_hamiltonian computed FROM the corresponding ρ
    resid_history = Vector{ITensor}(undef, history_length)
    HF_hamiltonian_history = Vector{ITensor}(undef, history_length)
    for i in 1:history_length
        HF_hamiltonian, resid = compute_history_tensors(ρ_history[i])
        resid_history[i] = resid
        HF_hamiltonian_history[i] = HF_hamiltonian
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

    ρ0 = ρ_history[end]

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
        if temperature === nothing
            T = 0.001
        elseif temperature isa Real
            T = temperature
        else
            T = temperature(counter + 1)
        end

        ρ_old = ρ
        ρ_new, HF_hamiltonian = iterate_ρ_tens_diis(
            problem, ρ_history, resid_history, HF_hamiltonian_history;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T    
        )

        ρ = projection(ρ_new)

        circshift!(ρ_history, 1)
        circshift!(resid_history, 1)
        circshift!(HF_hamiltonian_history, 1)

        ρ_history[end] = ρ
        HF_hamiltonian, resid = compute_history_tensors(ρ)
        resid_history[end] = resid
        HF_hamiltonian_history[end] = HF_hamiltonian

        normalized_resid = norm(resid) / norm(HF_hamiltonian) * norm(ρ)
        @show normalized_resid

        HF_energy_1 = trace_full_tensor(
            problem.settings,
            multiply_full_tensors(problem.settings, ρ, problem.hamiltonian)
        )
        HF_energy_2 = 0.5*trace_full_tensor(
            problem.settings,
            multiply_full_tensors(problem.settings, ρ, HF_hamiltonian)
        )
        HF_energy = HF_energy_1 + HF_energy_2
        @show HF_energy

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

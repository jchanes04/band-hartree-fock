using ITensors, Parameters, Distances, LinearAlgebra
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, OrderParameter
using .Utils
using .OrderParameters

function iterate_ρ_tens_diis(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_history::Vector{FullFoldedTensor}, resid_history::Vector{FullFoldedTensor}, HF_hamiltonian_history::Vector{FullFoldedTensor};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    history_length = length(ρ_history)

    length(resid_history) == history_length || throw(
        DimensionMismatch("ρ and residual histories have different lengths.")
    )

    length(HF_hamiltonian_history) == history_length || throw(
        DimensionMismatch("ρ and Hamiltonian histories have different lengths.")
    )

    history_length > 0 || throw(
        ArgumentError("DIIS history cannot be empty.")
    )

    # ------------------------------------------------------------
    # Construct Pulay system
    #
    # B_ij = <r_i, r_j> = Tr(r_i† r_j)
    # ------------------------------------------------------------

    pulay_system_mat = zeros(ComplexF64, history_length + 1, history_length + 1)

    pulay_rhs = zeros(ComplexF64, history_length + 1)

    for i in 1:history_length
        resid_i_dag = dag(resid_history[i])

        for j in i:history_length
            prod_tens = resid_i_dag * resid_history[j]

            overlap = tr(prod_tens)

            pulay_system_mat[i, j] = overlap
            pulay_system_mat[j, i] = conj(overlap)
        end
    end

    # Constraint:
    #
    #     Σ_i c_i = 1
    #
    # using the conventional augmented Pulay system.
    for i in 1:history_length
        pulay_system_mat[i, end] = -1
        pulay_system_mat[end, i] = -1
    end

    pulay_rhs[end] = -1

    sol_vec = pulay_system_mat \ pulay_rhs
    coeffs = sol_vec[1:history_length]

    # ------------------------------------------------------------
    # Extrapolate the HF Hamiltonian.
    #
    # FullFoldedTensor arithmetic is blockwise, so no explicit
    # RBZ/folding-index handling is needed here.
    # ------------------------------------------------------------

    HF_hamiltonian_new = coeffs[1] * HF_hamiltonian_history[1]

    for i in 2:history_length
        HF_hamiltonian_new += coeffs[i] * HF_hamiltonian_history[i]
    end

    # ------------------------------------------------------------
    # Diagonalize the extrapolated Hamiltonian.
    # ------------------------------------------------------------

    eigensystem = diagonalize_folded_hamiltonian(problem, HF_hamiltonian_new)

    T = temperature === nothing ? 0.001 : Float64(temperature)

    # ------------------------------------------------------------
    # Determine chemical potential.
    # ------------------------------------------------------------

    if filling_frac === nothing
        μ0 === nothing && throw(ArgumentError(
            "μ0 must be supplied when filling_frac is nothing."
        ))

        μ = Float64(μ0)

    else
        0 <= filling_frac <= 1 || throw(ArgumentError(
            "filling_frac must lie between 0 and 1."
        ))

        # All states stored in the ragged spectrum are physical.
        num_states = sum(length, eigensystem.energies)

        num_filled_states = filling_frac * num_states

        μ = find_μ(
            eigensystem.energies, num_filled_states;
            T = T
        )
    end

    # ------------------------------------------------------------
    # Fermi occupations, preserving ragged band structure.
    # ------------------------------------------------------------

    occupations = [
        [
            n_F(E, μ, T)
            for E in energies_k
        ]
        for energies_k in eigensystem.energies
    ]

    # ------------------------------------------------------------
    # Construct the new density matrix.
    # ------------------------------------------------------------

    ρ_new = construct_density_matrix_tensor(
        problem,
        eigensystem.wavefunctions,
        occupations
    )

    return ρ_new, HF_hamiltonian_new
end

function iterate_ρ_tens_diis(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_history::Vector{FullTensor{N}},
    resid_history::Vector{FullTensor{N}},
    HF_hamiltonian_history::Vector{FullTensor{N}};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs = problem.settings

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

    for i in 1:history_length
        pulay_system_mat[i, end] = -1
        pulay_system_mat[end, i] = -1
        pulay_rhs[i] = 0 
    end

    pulay_system_mat[end, end] = 0
    pulay_rhs[end] = -1

    sol_vec = pulay_system_mat \ pulay_rhs
    coeffs = sol_vec[1:history_length]

    HF_hamiltonian_new = coeffs[1] * HF_hamiltonian_history[1]
    for i in 2:history_length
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
        num_gridpoints = get_num_gridpoints(momentum_grid)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        μ = find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(Ek -> map(E -> n_F(E, μ, T), Ek), energies)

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
@with_kw struct DIISMethod{FuncType <: Function, TensType <: AbstractFullTensor} <: HFMethod
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Float64 = 1e-9
    history_length::Int64 = 6
    preload_history::Vector{TensType}
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::FuncType = x -> x
end

function run_DIIS(
    problem::HFProblem{D, N, MG, P, HT, MS}, method::DIISMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{
        OrderParameterList,
        Tuple{OrderParameterList, Int},
        Nothing
    } = nothing,
    logging::Bool = true
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack filling_frac,
        μ,
        termwise_tol,
        history_length,
        preload_history,
        max_iter,
        temperature,
        projection = method
    @unpack momentum_grid, iorbs = problem.settings

    # Exactly one filling specification must be supplied.
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError(
            "You must specify exactly one of `filling_frac` or `μ`."
        ))
    end

    length(preload_history) >= history_length || throw(ArgumentError(
        "DIIS requires at least $history_length preloaded density matrices, " *
        "but only $(length(preload_history)) were provided."
    ))

    # ------------------------------------------------------------
    # Temperature schedule
    # ------------------------------------------------------------

    get_temperature(iter::Int) =
        temperature === nothing ? 0.001 :
        temperature isa Real    ? Float64(temperature) :
                                  Float64(temperature(iter))

    # ------------------------------------------------------------
    # Initialize density-matrix history.
    #
    # Convention:
    #     ρ_history[1]   = oldest
    #     ρ_history[end] = newest
    # ------------------------------------------------------------

    preload_start = length(preload_history) - history_length + 1

    ρ_history = FullTensor{N}[
        preload_history[i]
        for i in preload_start:length(preload_history)
    ]

    # ------------------------------------------------------------
    # Construct the Hamiltonian and DIIS residual associated with ρ.
    #
    #     R = [H_HF, ρ] = H_HF ρ - ρ H_HF
    # ------------------------------------------------------------

    function compute_history_tensors(
        ρ::FullTensor{N}
    )
        H_tens = compute_hartree_tensor(problem, ρ)
        F_tens = compute_fock_tensor(problem, ρ)

        HF_hamiltonian = problem.hamiltonian + H_tens - F_tens

        Hρ = multiply_full_tensors(
            problem.settings,
            HF_hamiltonian,
            ρ
        )
        ρH = multiply_full_tensors(
            problem.settings,
            ρ,
            HF_hamiltonian
        )

        residual = Hρ - ρH

        return HF_hamiltonian, residual
    end

    # ------------------------------------------------------------
    # Initialize corresponding residual/Hamiltonian histories.
    # ------------------------------------------------------------

    resid_history = Vector{FullTensor{N}}(undef, history_length)
    HF_hamiltonian_history = Vector{FullTensor{N}}(undef, history_length)

    for i in 1:history_length
        HF_hamiltonian, residual = compute_history_tensors(ρ_history[i])

        HF_hamiltonian_history[i] = HF_hamiltonian
        resid_history[i] = residual
    end

    # ------------------------------------------------------------
    # Density-matrix trace setup
    # ------------------------------------------------------------

    ρ0 = ρ_history[end]

    if store_ρs === true
        save_ρs = true
        save_ρ_points = nothing

        ρ_trace = FullTensor{N}[ρ0]

    elseif store_ρs isa Int && store_ρs > 0
        save_ρs = true

        save_ρ_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_ρs)
        ))

        ρ_trace = FullTensor{N}[]

        if 0 in save_ρ_points
            push!(ρ_trace, ρ0)
        end

    else
        save_ρs = false
        save_ρ_points = nothing
        ρ_trace = nothing
    end

    # ------------------------------------------------------------
    # Order-parameter trace setup
    # ------------------------------------------------------------

    if store_order_params === nothing
        save_order_params = false
        save_order_param_points = nothing
        order_param_vec = nothing
        order_param_columns = nothing

    elseif store_order_params isa Tuple
        save_order_params = true

        order_param_vec = collect(store_order_params[1])

        save_order_param_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_order_params[2])
        ))

        order_param_columns = Vector{Vector{ComplexF64}}()

    else
        save_order_params = true
        save_order_param_points = nothing

        order_param_vec = collect(store_order_params)

        order_param_columns = Vector{Vector{ComplexF64}}()
    end

    if save_order_params &&
       (
           save_order_param_points === nothing ||
           0 in save_order_param_points
       )

        push!(
            order_param_columns,
            ComplexF64[
                op(problem, ρ0)
                for op in order_param_vec
            ]
        )
    end

    # ------------------------------------------------------------
    # Convergence normalization
    # ------------------------------------------------------------

    N_entries = sum(
        T -> prod(dim(i) for i in inds(T)),
        ρ0.tensors
    )

    # ------------------------------------------------------------
    # DIIS iteration
    # ------------------------------------------------------------

    ρ = ρ0

    counter = 0
    termwise_error = Inf

    termwise_error_list = Float64[]

    while counter < max_iter && termwise_error > termwise_tol

        ρ_old = ρ

        T = get_temperature(counter + 1)

        # --------------------------------------------------------
        # Pulay extrapolation + diagonalization.
        # --------------------------------------------------------

        ρ_new, _ = iterate_ρ_tens_diis(
            problem,
            ρ_history, resid_history, HF_hamiltonian_history;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T
        )

        ρ = projection(ρ_new)

        # --------------------------------------------------------
        # Compute history quantities from the NEW density matrix.
        # --------------------------------------------------------

        HF_hamiltonian, residual = compute_history_tensors(ρ)

        # --------------------------------------------------------
        # Drop oldest DIIS entry and append newest.
        #
        # History is ordered oldest -> newest.
        # --------------------------------------------------------

        for i in 1:(history_length - 1)
            ρ_history[i] = ρ_history[i + 1]
            resid_history[i] = resid_history[i + 1]
            HF_hamiltonian_history[i] = HF_hamiltonian_history[i + 1]
        end

        ρ_history[end] = ρ
        resid_history[end] = residual
        HF_hamiltonian_history[end] = HF_hamiltonian

        # --------------------------------------------------------
        # Convergence
        # --------------------------------------------------------

        counter += 1

        error = norm(ρ - ρ_old)
        termwise_error = error / N_entries

        push!(termwise_error_list, termwise_error)

        # Useful DIIS-specific diagnostic.
        normalized_resid = norm(residual) / (norm(HF_hamiltonian) * norm(ρ))

        # --------------------------------------------------------
        # Store density matrix
        # --------------------------------------------------------

        if save_ρs &&
           (
               save_ρ_points === nothing ||
               counter in save_ρ_points
           )

            push!(ρ_trace, ρ)
        end

        # --------------------------------------------------------
        # Store order parameters
        # --------------------------------------------------------

        if save_order_params &&
           (
               save_order_param_points === nothing ||
               counter in save_order_param_points
           )

            push!(
                order_param_columns,
                ComplexF64[
                    op(problem, ρ)
                    for op in order_param_vec
                ]
            )
        end

        if logging
            println(
                "Iteration $counter: " *
                "ϵ = $error, " *
                "ϵ/N = $termwise_error, " *
                "DIIS residual = $normalized_resid"
            )
        end
    end

    # ------------------------------------------------------------
    # Finalize order-parameter matrix
    # ------------------------------------------------------------

    if save_order_params
        if isempty(order_param_columns)
            order_param_vals = Matrix{ComplexF64}(
                undef,
                length(order_param_vec),
                0
            )
        else
            order_param_vals = reduce(hcat, order_param_columns)
        end
    else
        order_param_vals = nothing
    end

    converged = (termwise_error <= termwise_tol)

    return HFResult(
        ρ_final = ρ,
        converged = converged,
        preloaded = false,
        n_iter = counter,
        errors = termwise_error_list,
        energies = nothing,
        ρ_trace = ρ_trace,
        order_param_trace = order_param_vals,
        order_params = order_param_vec
    )
end

function run_DIIS(
    problem::HFProblem{D, N, MG, P, HT, MS},
    method::DIISMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{
        OrderParameterList,
        Tuple{OrderParameterList, Int},
        Nothing
    } = nothing,
    logging::Bool = true
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack filling_frac,
        μ,
        termwise_tol,
        history_length,
        preload_history,
        max_iter,
        temperature,
        projection = method

    @unpack momentum_grid, iorbs = problem.settings

    # Exactly one filling specification must be supplied.
    if (filling_frac === nothing) == (μ === nothing)
        throw(ArgumentError(
            "You must specify exactly one of `filling_frac` or `μ`."
        ))
    end

    length(preload_history) >= history_length || throw(ArgumentError(
        "DIIS requires at least $history_length preloaded density matrices, " *
        "but only $(length(preload_history)) were provided."
    ))

    # ------------------------------------------------------------
    # Temperature schedule
    # ------------------------------------------------------------

    get_temperature(iter::Int) =
        temperature === nothing ? 0.001 :
        temperature isa Real    ? Float64(temperature) :
                                  Float64(temperature(iter))

    # ------------------------------------------------------------
    # Fold H0 once.
    # ------------------------------------------------------------

    folded_H0 = fold_full_tensor(problem, problem.hamiltonian)

    # ------------------------------------------------------------
    # Convert preload history to the ragged representation.
    #
    # This keeps compatibility with FullTensor histories while making
    # FullFoldedTensor the internal representation from here onward.
    # ------------------------------------------------------------

    function to_folded_ρ(ρ)
        if ρ isa FullFoldedTensor
            return ρ

        elseif ρ isa FullTensor
            return fold_full_tensor(problem, ρ)

        else
            throw(ArgumentError(
                "Unsupported density-matrix type in preload_history: $(typeof(ρ))."
            ))
        end
    end

    preload_start = length(preload_history) - history_length + 1

    ρ_history = FullFoldedTensor[
        to_folded_ρ(preload_history[i])
        for i in preload_start:length(preload_history)
    ]

    # ------------------------------------------------------------
    # Construct the Hamiltonian and DIIS residual associated with ρ.
    #
    #     R = [H_HF, ρ] = H_HF ρ - ρ H_HF
    # ------------------------------------------------------------

    function compute_history_tensors(
        ρ::FullFoldedTensor
    )
        H_tens = compute_hartree_tensor(problem, ρ)

        F_tens = compute_fock_tensor(problem, ρ)

        HF_hamiltonian = folded_H0 + H_tens - F_tens

        Hρ = HF_hamiltonian * ρ
        ρH = ρ * HF_hamiltonian

        residual = Hρ - ρH

        return HF_hamiltonian, residual
    end

    # ------------------------------------------------------------
    # Initialize corresponding residual/Hamiltonian histories.
    # ------------------------------------------------------------

    resid_history = Vector{FullFoldedTensor}(undef, history_length)

    HF_hamiltonian_history = Vector{FullFoldedTensor}(undef, history_length)

    for i in 1:history_length
        HF_hamiltonian, residual = compute_history_tensors(ρ_history[i])

        HF_hamiltonian_history[i] = HF_hamiltonian

        resid_history[i] = residual
    end

    # ------------------------------------------------------------
    # Density-matrix trace setup
    # ------------------------------------------------------------

    ρ0 = ρ_history[end]

    if store_ρs === true
        save_ρs = true
        save_ρ_points = nothing

        ρ_trace = FullFoldedTensor[ρ0]

    elseif store_ρs isa Int && store_ρs > 0
        save_ρs = true

        save_ρ_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_ρs)
        ))

        ρ_trace = FullFoldedTensor[]

        if 0 in save_ρ_points
            push!(ρ_trace, ρ0)
        end

    else
        save_ρs = false
        save_ρ_points = nothing
        ρ_trace = nothing
    end

    # ------------------------------------------------------------
    # Order-parameter trace setup
    # ------------------------------------------------------------

    if store_order_params === nothing
        save_order_params = false
        save_order_param_points = nothing
        order_param_vec = nothing
        order_param_columns = nothing

    elseif store_order_params isa Tuple
        save_order_params = true

        order_param_vec = collect(store_order_params[1])

        save_order_param_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_order_params[2])
        ))

        order_param_columns = Vector{Vector{ComplexF64}}()

    else
        save_order_params = true
        save_order_param_points = nothing

        order_param_vec = collect(store_order_params)

        order_param_columns = Vector{Vector{ComplexF64}}()
    end

    if save_order_params &&
       (
           save_order_param_points === nothing ||
           0 in save_order_param_points
       )

        push!(
            order_param_columns,
            ComplexF64[
                op(problem, ρ0)
                for op in order_param_vec
            ]
        )
    end

    # ------------------------------------------------------------
    # Convergence normalization
    # ------------------------------------------------------------

    N_entries = sum(
        T -> prod(dim(i) for i in inds(T)),
        ρ0.tensors
    )

    # ------------------------------------------------------------
    # DIIS iteration
    # ------------------------------------------------------------

    ρ = ρ0

    counter = 0
    error = Inf
    termwise_error = Inf

    termwise_error_list = Float64[]

    while counter < max_iter && termwise_error > termwise_tol

        ρ_old = ρ

        T = get_temperature(counter + 1)

        # --------------------------------------------------------
        # Pulay extrapolation + diagonalization.
        # --------------------------------------------------------

        ρ_new, _ = iterate_ρ_tens_diis(
            problem,
            ρ_history, resid_history, HF_hamiltonian_history;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T
        )

        ρ = projection(ρ_new)

        # --------------------------------------------------------
        # Compute history quantities from the NEW density matrix.
        # --------------------------------------------------------

        HF_hamiltonian, residual = compute_history_tensors(ρ)

        # --------------------------------------------------------
        # Drop oldest DIIS entry and append newest.
        #
        # Explicit shifting avoids ambiguity about circshift!
        # direction.
        # --------------------------------------------------------

        for i in 1:(history_length - 1)
            ρ_history[i] = ρ_history[i + 1]

            resid_history[i] = resid_history[i + 1]

            HF_hamiltonian_history[i] = HF_hamiltonian_history[i + 1]
        end

        ρ_history[end] = ρ
        resid_history[end] = residual
        HF_hamiltonian_history[end] = HF_hamiltonian

        # --------------------------------------------------------
        # Convergence
        # --------------------------------------------------------

        counter += 1

        error = norm(ρ - ρ_old)
        termwise_error = error / N_entries

        push!(termwise_error_list, termwise_error)

        # Useful DIIS-specific diagnostic.
        normalized_resid = norm(residual) / ( norm(HF_hamiltonian) * norm(ρ))

        # --------------------------------------------------------
        # Store density matrix
        # --------------------------------------------------------

        if save_ρs &&
           (
               save_ρ_points === nothing ||
               counter in save_ρ_points
           )

            push!(ρ_trace, ρ)
        end

        # --------------------------------------------------------
        # Store order parameters
        # --------------------------------------------------------

        if save_order_params &&
           (
               save_order_param_points === nothing ||
               counter in save_order_param_points
           )

            push!(
                order_param_columns,
                ComplexF64[
                    op(problem, ρ)
                    for op in order_param_vec
                ]
            )
        end

        if logging
            println(
                "Iteration $counter: " *
                "ϵ = $error, " *
                "ϵ/N = $termwise_error, " *
                "DIIS residual = $normalized_resid"
            )
        end
    end

    # ------------------------------------------------------------
    # Finalize order-parameter matrix
    # ------------------------------------------------------------

    if save_order_params
        if isempty(order_param_columns)
            order_param_vals = Matrix{ComplexF64}(
                undef,
                length(order_param_vec),
                0
            )
        else
            order_param_vals = reduce(hcat, order_param_columns)
        end
    else
        order_param_vals = nothing
    end

    converged = (termwise_error <= termwise_tol)

    return HFResult(
        ρ_final = ρ,
        converged = converged,
        preloaded = false,
        n_iter = counter,
        errors = termwise_error_list,
        energies = nothing,
        ρ_trace = ρ_trace,
        order_param_trace = order_param_vals,
        order_params = order_param_vec
    )
end

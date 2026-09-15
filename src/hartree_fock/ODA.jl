using ITensors, Parameters, Distances
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, OrderParameter
using .Utils
using .OrderParameters

function iterate_ρ_tens_oda(
    folded_H0::FullFoldedTensor,
    hartree_tens::FullFoldedTensor,
    fock_tens::FullFoldedTensor,
    problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing,
    μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    T = temperature === nothing ? 0.001 : Float64(temperature)

    # ------------------------------------------------------------
    # Construct HF Hamiltonian blockwise.
    # ------------------------------------------------------------

    HF_hamiltonian = folded_H0 + hartree_tens - fock_tens

    # ------------------------------------------------------------
    # Diagonalize the ragged HF Hamiltonian.
    # ------------------------------------------------------------

    eigensystem = diagonalize_folded_hamiltonian(
        problem,
        HF_hamiltonian
    )

    # ------------------------------------------------------------
    # Determine chemical potential.
    # ------------------------------------------------------------

    if filling_frac === nothing
        μ0 === nothing && throw(
            ArgumentError(
                "μ0 must be supplied when filling_frac is nothing."
            )
        )

        μ = Float64(μ0)

    else
        0 <= filling_frac <= 1 || throw(
            ArgumentError(
                "filling_frac must lie between 0 and 1."
            )
        )

        # Every stored eigenvalue corresponds to one physical state.
        num_states = sum(length, eigensystem.energies)

        num_filled_states = filling_frac * num_states

        μ = find_μ(
            eigensystem.energies,
            num_filled_states;
            T = T
        )
    end

    # ------------------------------------------------------------
    # Compute occupations, preserving the ragged structure.
    # ------------------------------------------------------------

    occupations = [
        [
            n_F(E, μ, T)
            for E in energies_k
        ]
        for energies_k in eigensystem.energies
    ]

    # ------------------------------------------------------------
    # Construct the new density matrix:
    #
    #     ρ_k = U_k f_k U_k†
    # ------------------------------------------------------------

    ρ_tens = construct_density_matrix_tensor(
        problem,
        eigensystem.wavefunctions,
        eigensystem.band_indices,
        occupations
    )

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

function mix_ρ_oda(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_old::FullFoldedTensor,
    ρ_new::FullFoldedTensor,
    HF_hamiltonian::FullFoldedTensor
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    Δρ = ρ_new - ρ_old

    # Change in the interaction contribution to the HF Hamiltonian.
    Δρ_H_tens = compute_hartree_tensor(problem, Δρ)
    Δρ_F_tens = compute_fock_tensor(problem, Δρ)

    ΔHF_interacting = Δρ_H_tens - Δρ_F_tens

    # First derivative of the HF energy at ρ_old along Δρ.
    linear_term = trace_full_folded_tensor(
        problem,
        multiply_full_folded_tensors(
            problem,
            Δρ,
            HF_hamiltonian
        )
    )

    # Second derivative along Δρ.
    quadratic_term = trace_full_folded_tensor(
        problem,
        multiply_full_folded_tensors(
            problem,
            Δρ,
            ΔHF_interacting
        )
    )

    a = real(linear_term)
    b = real(quadratic_term)

    # Along
    #
    #   ρ(λ) = ρ_old + λ Δρ
    #
    # the HF energy is
    #
    #   E(λ) = E(0) + a λ + (b/2) λ².
    #
    # Minimize over the allowed interval 0 ≤ λ ≤ 1.
    if b > 0
        mix_frac = clamp(-a / b, 0.0, 1.0)
    else
        # Concave/linear case: minimum must occur at an endpoint.
        ΔE_at_1 = a + b / 2
        mix_frac = ΔE_at_1 < 0 ? 1.0 : 0.0
    end

    return mix_frac * ρ_new + (1 - mix_frac) * ρ_old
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
    ρ0::Union{FullTensor, FullFoldedTensor, ITensor, Nothing} = nothing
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
    problem::HFProblem{D, N, MG, P, HT, MS},
    method::ODAMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction, HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
}
    @unpack ρ0,
        filling_frac,
        μ,
        termwise_tol,
        max_iter,
        temperature,
        projection = method

    @unpack momentum_grid, iorbs = problem.settings

    # Exactly one filling specification must be supplied.
    if (filling_frac === nothing) == (μ === nothing)
        throw(
            ArgumentError(
                "You must specify exactly one of `filling_frac` or `μ`."
            )
        )
    end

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

    full_H0 = FullTensor{N}(tensor = problem.hamiltonian)

    folded_H0 = fold_full_tensor(problem, full_H0)

    # ------------------------------------------------------------
    # Construct initial density matrix
    # ------------------------------------------------------------

    if ρ0 === nothing
        logging && println("Finding ground state ρ...")

        zero_self_energy = FullFoldedTensor(
            tensors = [
                ITensor(ComplexF64, inds(H0_k)...)
                for H0_k in folded_H0.tensors
            ]
        )

        T0 = get_temperature(1)

        folded_ρ0, _ = iterate_ρ_tens_oda(
            folded_H0, zero_self_energy, zero_self_energy, problem;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T0
        )

        logging && println("Initial ρ constructed!")

    elseif ρ0 isa FullTensor
        folded_ρ0 = construct_folded_density_matrix_tensor(problem, ρ0)

    elseif ρ0 isa FullFoldedTensor
        folded_ρ0 = ρ0

    elseif ρ0 isa ITensor
        # Optional legacy support for a raw full-BZ ITensor.
        momentum_indices = get_momentum_indices(momentum_grid)

        orb_inds = Tuple(values(iorbs))
        orb_inds_p = map(prime, orb_inds)

        if hasinds(
            ρ0,
            momentum_indices..., orb_inds..., orb_inds_p...
        )
            folded_ρ0 = construct_folded_density_matrix_tensor(
                problem, FullTensor{N}(tensor = ρ0)
            )
        else
            throw(ArgumentError(
                "A raw ITensor ρ0 must have ordinary full-BZ indices. " *
                "Folded initial states must be supplied as FullFoldedTensor."
            ))
        end

    else
        throw(ArgumentError(
            "ρ0 must be nothing, FullTensor, FullFoldedTensor, " *
            "or a legacy full-BZ ITensor."
        ))
    end

    # ------------------------------------------------------------
    # Validate folding structure
    # ------------------------------------------------------------

    folding_indices = get_folding_indices(problem)

    nkr = length(folding_indices)

    length(folded_ρ0.tensors) == nkr || throw(
        DimensionMismatch(
            "Initial density matrix has $(length(folded_ρ0.tensors)) " *
            "RBZ blocks; expected $nkr."
        )
    )

    # Total number of scalar density-matrix entries.
    N_entries = sum(
        T -> prod(dim(i) for i in inds(T)),
        folded_ρ0.tensors
    )

    # ------------------------------------------------------------
    # Density-matrix trace setup
    # ------------------------------------------------------------

    if store_ρs === true
        save_ρs = true
        save_ρ_points = nothing
        ρ_trace = FullFoldedTensor[folded_ρ0]

    elseif store_ρs isa Int && store_ρs > 0
        save_ρs = true

        save_ρ_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_ρs)
        ))

        ρ_trace = FullFoldedTensor[]

        if 0 in save_ρ_points
            push!(ρ_trace, folded_ρ0)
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

        order_param_vec = collect(
            store_order_params[1]
        )

        save_order_param_points = unique(round.(
            Int,
            LinRange(0, max_iter, store_order_params[2])
        ))

        order_param_columns =
            Vector{Vector{ComplexF64}}()

    else
        save_order_params = true
        save_order_param_points = nothing
        order_param_vec = collect(store_order_params)

        order_param_columns =
            Vector{Vector{ComplexF64}}()
    end

    # Iteration-zero order parameters.
    if save_order_params &&
       (
           save_order_param_points === nothing ||
           0 in save_order_param_points
       )

        vals = ComplexF64[
            op(problem, folded_ρ0)
            for op in order_param_vec
        ]

        push!(order_param_columns, vals)
    end

    # ------------------------------------------------------------
    # ODA iteration
    # ------------------------------------------------------------

    ρ = folded_ρ0

    counter = 0
    error = Inf
    termwise_error = Inf

    termwise_error_list = Float64[]

    while counter < max_iter && termwise_error > termwise_tol
        ρ_old = ρ

        H_tens = compute_hartree_tensor(problem, ρ_old)

        F_tens = compute_fock_tensor(problem, ρ_old)

        T = get_temperature(counter + 1)

        # Unmixed SCF minimizer and HF Hamiltonian evaluated at ρ_old.
        ρ_new, HF_hamiltonian = iterate_ρ_tens_oda(
            folded_H0, H_tens, F_tens, problem;
            filling_frac = filling_frac, μ0 = μ,
            temperature = T
        )

        # ODA line minimization between ρ_old and ρ_new.
        ρ_mixed = mix_ρ_oda(problem, ρ_old, ρ_new, HF_hamiltonian)

        ρ = projection(ρ_mixed)

        counter += 1

        # --------------------------------------------------------
        # Convergence
        # --------------------------------------------------------

        error = norm(ρ - ρ_old)
        termwise_error = error / N_entries

        push!(termwise_error_list, termwise_error)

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

            vals = ComplexF64[
                op(problem, ρ)
                for op in order_param_vec
            ]

            push!(order_param_columns, vals)
        end

        if logging
            println(
                "Iteration $counter: " *
                "ϵ = $error, " *
                "ϵ/N = $termwise_error"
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

    converged = termwise_error <= termwise_tol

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

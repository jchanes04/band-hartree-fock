using ITensors, Parameters, Distances, LinearAlgebra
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
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: FoldedMomentum{N_fold, D}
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
        occupations
    )

    return ρ_tens, HF_hamiltonian
end

function iterate_ρ_tens_oda(
    hartree_tens::FullTensor{N}, fock_tens::FullTensor{N}, problem::HFProblem{D, N, MG, P, HT, MS};
    filling_frac::Union{Real, Nothing} = nothing, μ0::Union{Real, Nothing} = nothing,
    temperature::Union{Real, Nothing} = nothing
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack momentum_grid, iorbs = problem.settings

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
        num_gridpoints = get_num_gridpoints(momentum_grid)
        num_filled_states = filling_frac * num_gridpoints * states_per_k
        μ = find_μ(energies, num_filled_states; T=T)
    end
    
    mixings = map(Ek -> map(E -> n_F(E, μ, T), Ek), energies)

    ρ_tens = construct_density_matrix_tensor(problem, eigenwavefunctions, mixings)

    return ρ_tens, HF_hamiltonian
end

function mix_ρ_oda(
    problem::HFProblem{D, N, MG, P, HT, MS},
    ρ_old::FullTensor{N}, ρ_new::FullTensor{N}, HF_hamiltonian::FullTensor{N}
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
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
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    Δρ = ρ_new - ρ_old

    # Linear response of the interaction Hamiltonian.
    #
    # Since Hartree and Fock are linear in ρ,
    #
    #   H_H[ρ_old + λΔρ]
    #       = H_H[ρ_old] + λ H_H[Δρ]
    #
    # and similarly for Fock.
    ΔH_tens = compute_hartree_tensor(problem, Δρ)
    ΔF_tens = compute_fock_tensor(problem, Δρ)

    # First derivative of the HF energy along Δρ.
    a = real_inner(
        Δρ,
        HF_hamiltonian
    )

    # Second derivative along Δρ.
    #
    # Avoid explicitly constructing
    #
    #   ΔHF_interacting = ΔH_tens - ΔF_tens
    #
    # since only its inner product with Δρ is needed.
    b =
        real_inner(Δρ, ΔH_tens) -
        real_inner(Δρ, ΔF_tens)

    if b > 0
        mix_frac = clamp(-a / b, 0.001, 1.0)
    else
        # Concave/linear case: minimum occurs at an endpoint.
        ΔE_at_1 = a + b / 2
        mix_frac = ΔE_at_1 < 0 ? 1.0 : 0.0
    end

    ρ_mixed = ρ_old + mix_frac * Δρ

    # Return ΔH and ΔF so run_ODA can construct the interaction
    # tensors corresponding to ρ_mixed without recomputing them.
    return ρ_mixed, mix_frac, ΔH_tens, ΔF_tens
end

"""
Settings for an instance of a solver using the Optimal Damping Algorithm (ODA) method

This struct has been defined to use keyword arguments in the constructor.

# Fields
- `ρ0::Union{FullTensor, FullFoldedTensor}`: (Optional) Initial density matrix to start iteration.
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
@with_kw struct ODAMethod{FuncType <: Function} <: HFMethod
    ρ0::Union{FullTensor, FullFoldedTensor, Nothing} = nothing
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Float64 = 1e-9
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::FuncType = x -> x
end

function run_ODA(
    problem::HFProblem{D, N, MG, P, HT, MS}, method::ODAMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
) where {
    D, N,
    MG <: MomentumGrid{D, N}, P <: AbstractInteraction,
    HT <: HartreeTreatment, MS <: UniformMomentum
}
    @unpack ρ0,
        filling_frac,
        μ,
        termwise_tol,
        max_iter,
        temperature,
        projection = method
    @unpack momentum_grid, iorbs = problem.settings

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
            num_gridpoints = get_num_gridpoints(momentum_grid)
            num_filled_states = filling_frac * num_gridpoints * states_per_k
            μ = find_μ(energies, num_filled_states; T=T)
        end

        mixings = map(Ek -> map(E -> n_F(E, μ, T), Ek), energies)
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
        ρ_trace = FullTensor{N}[ρ0]
    elseif store_ρs isa Int && store_ρs > 0
        save_ρs = true
        save_ρ_points = unique(round.(Int, LinRange(0, max_iter, store_ρs)))
        ρ_trace = FullTensor{N}[]

        if 0 in save_ρ_points
            push!(ρ_trace, ρ0)
        end
    else
        save_ρs = false
        save_ρ_points = nothing
        ρ_trace = nothing
    end

    if store_order_params === nothing
        save_order_params = false
        save_order_param_points = nothing
        order_param_vec = nothing
        order_param_columns = nothing
    elseif store_order_params isa Tuple
        save_order_params = true
        save_order_param_points = unique(round.(Int, LinRange(0, max_iter, store_order_params[2])))
        order_param_vec = collect(store_order_params[1])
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

    ρ = ρ0
    N_entries = sum(
        T -> prod(dim(i) for i in inds(T)),
        ρ0.tensors
    )
	counter = 0
    termwise_error_list = Float64[]
    termwise_error = Inf
	while counter < max_iter && termwise_error >= termwise_tol
        H_tens = compute_hartree_tensor(problem, ρ)
		F_tens = compute_fock_tensor(problem, ρ)
        ρ_old::FullTensor = ρ
        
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

        counter += 1
        error = norm(ρ - ρ_old)
        termwise_error = error / N_entries
        push!(termwise_error_list, termwise_error)

        if save_ρs &&
           (
               save_ρ_points === nothing ||
               counter in save_ρ_points
           )
            push!(ρ_trace, ρ)
        end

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
            println("Iteration $counter: ϵ = $error")
        end
	end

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

    result = HFResult(
        ρ_final = ρ,
        converged = (termwise_error <= termwise_tol),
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
    store_order_params::Union{
        OrderParameterList,
        Tuple{OrderParameterList, Int},
        Nothing
    } = nothing,
    logging::Bool = true
) where {
    D, N, N_fold,
    MG <: MomentumGrid{D, N},
    P <: AbstractInteraction,
    HT <: HartreeTreatment,
    MS <: FoldedMomentum{N_fold, D}
}
    @unpack ρ0,
        filling_frac,
        μ,
        termwise_tol,
        max_iter,
        temperature,
        projection = method

    @unpack momentum_grid, iorbs = problem.settings

    logging && println("Running ODA!")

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

    folded_H0 = fold_full_tensor(
        problem,
        problem.hamiltonian
    )

    # ------------------------------------------------------------
    # Construct initial density matrix
    # ------------------------------------------------------------

    if ρ0 === nothing
        logging && println("Finding ground state ρ...")

        zero_self_energy = FullFoldedTensor(
            tensors = [
                ITensor(
                    ComplexF64,
                    inds(H0_k)...
                )
                for H0_k in folded_H0.tensors
            ]
        )

        T0 = get_temperature(1)

        folded_ρ0, _ = iterate_ρ_tens_oda(
            folded_H0,
            zero_self_energy,
            zero_self_energy,
            problem;
            filling_frac = filling_frac,
            μ0 = μ,
            temperature = T0
        )

        logging && println("Initial ρ constructed!")

    elseif ρ0 isa FullTensor
        folded_ρ0 = fold_full_tensor(
            problem,
            ρ0
        )

    elseif ρ0 isa FullFoldedTensor
        folded_ρ0 = ρ0

    else
        throw(
            ArgumentError(
                "ρ0 must be nothing, FullTensor, FullFoldedTensor, " *
                "or a legacy full-BZ ITensor."
            )
        )
    end

    # ------------------------------------------------------------
    # Validate folding structure
    # ------------------------------------------------------------

    folding_indices = get_folding_indices(problem)

    nkr = length(folding_indices)

    length(folded_ρ0.tensors) == nkr || throw(
        DimensionMismatch(
            "Initial density matrix has " *
            "$(length(folded_ρ0.tensors)) RBZ blocks; " *
            "expected $nkr."
        )
    )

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

        save_ρ_points = unique(
            round.(
                Int,
                LinRange(
                    0,
                    max_iter,
                    store_ρs
                )
            )
        )

        ρ_trace = FullFoldedTensor[]

        if 0 in save_ρ_points
            push!(
                ρ_trace,
                folded_ρ0
            )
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

        save_order_param_points = unique(
            round.(
                Int,
                LinRange(
                    0,
                    max_iter,
                    store_order_params[2]
                )
            )
        )

        order_param_columns =
            Vector{Vector{ComplexF64}}()

    else
        save_order_params = true
        save_order_param_points = nothing
        order_param_vec = collect(
            store_order_params
        )

        order_param_columns =
            Vector{Vector{ComplexF64}}()
    end

    if save_order_params &&
       (
           save_order_param_points === nothing ||
           0 in save_order_param_points
       )

        vals = ComplexF64[
            op(problem, folded_ρ0)
            for op in order_param_vec
        ]

        push!(
            order_param_columns,
            vals
        )
    end

    # ------------------------------------------------------------
    # ODA iteration
    # ------------------------------------------------------------

    logging && println(
        "Beginning ODA iteration!"
    )

    ρ = folded_ρ0

    counter = 0
    termwise_error = Inf

    termwise_error_list = Float64[]

    # Interaction tensors corresponding to the current ρ.
    #
    # After the first iteration these can normally be updated from the
    # ΔH/ΔF tensors calculated by ODA rather than recomputed.
    H_tens_cache = nothing
    F_tens_cache = nothing
    local interaction_cache_valid = false

    # Reusing the interaction tensors is exactly valid when projection
    # leaves ρ_mixed unchanged.
    #
    # This covers the normal projection = identity case. If you use a
    # nontrivial projection, fall back to recomputing H/F so that the
    # cached Hamiltonian always corresponds exactly to the projected ρ.
    can_reuse_after_projection =
        projection === identity

    while counter < max_iter &&
          termwise_error > termwise_tol

        ρ_old = ρ

        # --------------------------------------------------------
        # Interaction Hamiltonian at ρ_old
        # --------------------------------------------------------

        if !interaction_cache_valid
            logging && println(
                "Computing Hartree tensor..."
            )

            H_tens_cache =
                compute_hartree_tensor(
                    problem,
                    ρ_old
                )

            F_tens_cache =
                compute_fock_tensor(
                    problem,
                    ρ_old
                )

            local interaction_cache_valid = true
        end

        H_tens =
            H_tens_cache::FullFoldedTensor

        F_tens =
            F_tens_cache::FullFoldedTensor

        T = get_temperature(
            counter + 1
        )

        # Unmixed SCF minimizer and HF Hamiltonian evaluated at ρ_old.
        ρ_new, HF_hamiltonian =
            iterate_ρ_tens_oda(
                folded_H0,
                H_tens,
                F_tens,
                problem;
                filling_frac = filling_frac,
                μ0 = μ,
                temperature = T
            )

        # --------------------------------------------------------
        # ODA line minimization
        # --------------------------------------------------------

        (
            ρ_mixed,
            mix_frac,
            ΔH_tens,
            ΔF_tens
        ) = mix_ρ_oda(
            problem,
            ρ_old,
            ρ_new,
            HF_hamiltonian
        )

        ρ = projection(
            ρ_mixed
        )

        # --------------------------------------------------------
        # Reuse the ODA interaction calculation
        # --------------------------------------------------------
        #
        # Since
        #
        #   ρ_mixed = ρ_old + λ Δρ,
        #
        # linearity gives
        #
        #   H_H[ρ_mixed]
        #       = H_H[ρ_old] + λ H_H[Δρ]
        #
        #   H_F[ρ_mixed]
        #       = H_F[ρ_old] + λ H_F[Δρ].
        #
        # Thus these are exactly the Hartree/Fock tensors required by
        # the next ODA iteration.

        if can_reuse_after_projection
            H_tens_cache =
                H_tens +
                mix_frac * ΔH_tens

            F_tens_cache =
                F_tens +
                mix_frac * ΔF_tens

            interaction_cache_valid = true
        else
            # A general projection can alter ρ_mixed, so the linearly
            # updated interaction tensors may no longer correspond to ρ.
            interaction_cache_valid = false
        end

        counter += 1

        # --------------------------------------------------------
        # Convergence
        # --------------------------------------------------------

        raw_error = norm(
            ρ_new - ρ_old
        )

        mixed_error = norm(
            ρ - ρ_old
        )

        termwise_error =
            mixed_error / N_entries

        push!(
            termwise_error_list,
            termwise_error
        )

        # --------------------------------------------------------
        # Store density matrix
        # --------------------------------------------------------

        if save_ρs &&
           (
               save_ρ_points === nothing ||
               counter in save_ρ_points
           )

            push!(
                ρ_trace,
                ρ
            )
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

            push!(
                order_param_columns,
                vals
            )
        end

        if logging
            println(
                "Iteration $counter: " *
                "λ = $mix_frac, " *
                "unmixed ϵ = $raw_error, " *
                "ϵ = $mixed_error, " *
                "ϵ/N = $termwise_error"
            )
        end
    end

    # ------------------------------------------------------------
    # Finalize order-parameter matrix
    # ------------------------------------------------------------

    if save_order_params
        if isempty(order_param_columns)
            order_param_vals =
                Matrix{ComplexF64}(
                    undef,
                    length(order_param_vec),
                    0
                )
        else
            order_param_vals =
                reduce(
                    hcat,
                    order_param_columns
                )
        end
    else
        order_param_vals = nothing
    end

    converged =
        termwise_error <= termwise_tol

    return HFResult(
        ρ_final = ρ,
        converged = converged,
        preloaded = false,
        n_iter = counter,
        errors = termwise_error_list,
        energies = nothing,
        ρ_trace = ρ_trace,
        order_param_trace =
            order_param_vals,
        order_params =
            order_param_vec
    )
end

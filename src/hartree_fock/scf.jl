using ITensors, Parameters, LinearAlgebra
using ..BandHartreeFock
using .Utils
using .OrderParameters

# Propose the thermal density of the uniform mean-field Hamiltonian.
function iterate_ρ_tens_scf(
    hartree::FullTensor{N}, fock::FullTensor{N}, problem::HFProblem;
    filling_frac::Union{Nothing, Real} = nothing, μ0::Union{Nothing, Real} = nothing,
    temperature::Union{Nothing,Real,Function} = nothing
) where N
    return _density_from_hamiltonian(
        problem,
        Utils._assemble_mean_field(problem, problem.hamiltonian, hartree, fock);
        filling_frac, μ0, temperature
    )
end

# Propose the thermal density of the folded mean-field Hamiltonian.
function iterate_ρ_tens_scf(
    H0::FullFoldedTensor, hartree::FullFoldedTensor, fock::FullFoldedTensor, problem::HFProblem;
    filling_frac::Union{Nothing, Real} = nothing, μ0::Union{Nothing, Real} = nothing,
    temperature::Union{Nothing,Real,Function} = nothing
)
    return _density_from_hamiltonian(problem,
        Utils._assemble_mean_field(problem, H0, hartree, fock); filling_frac, μ0, temperature)
end

"""
    NaiveSCF(; ρ0=nothing, filling_frac=nothing, μ=nothing, ...)

Linear density mixing with exactly one of `filling_frac` or `μ` specified.
An omitted `ρ0` uses the noninteracting thermal density; folded problems also
accept momentum-diagonal `FullTensor` initial states. `mix_frac` (default 0.1)
lies in [0,1]. `temperature` is positive or an iteration-dependent function.
`termwise_tol` bounds the RMS unmixed, projected SCF residual, as in ODA;
small mixing fractions cannot falsely declare convergence. Negative tolerances
disable early termination. `projection` defaults to `identity`.
"""
@with_kw struct NaiveSCF{ProjFunc <: Function} <: HFMethod
    ρ0::Union{FullTensor, FullFoldedTensor, Nothing} = nothing
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Float64 = 1e-9
    max_iter::Int64 = 60
    mix_frac::Float64 = 0.1
    temperature::Union{Real, Nothing, Function} = nothing
    projection::ProjFunc = identity
end

# Run uniform or folded SCF with one reusable interaction workspace and linear mixing.
function naive_SCF(
    problem::HFProblem, method::NaiveSCF;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true
)
    _check_iteration_settings(method)
    isfinite(method.mix_frac) && 0 <= method.mix_frac <= 1 || throw(ArgumentError("mix_frac must lie between 0 and 1."))
    
    T0 = _solver_temperature(method.temperature, 1)
    H0 = _initial_hamiltonian(problem, problem.momentum_structure)
    ρ = _initial_density(
        problem, method.ρ0, H0, T0;
        filling_frac = method.filling_frac, μ = method.μ
    )
    _density_entropy(ρ) # Validate Hermiticity and occupation bounds.
    _check_particle_count(problem, ρ, method.filling_frac)
    history = _iteration_history(
        problem, ρ, method.max_iter;
        store_ρs, store_order_params
    )
    method.max_iter == 0 && return _iteration_result(ρ, false, 0, Float64[], history)
    workspace = Utils.interaction_workspace(problem)
    normalization = sqrt(sum(ρ_block -> prod(dim, inds(ρ_block)), ρ.tensors))
    projection = method.projection
    skip_project = projection === identity
    errors = Float64[]
    counter = 0
    converged = false

    logging && println("Running SCF!")
    while counter < method.max_iter && !converged
        hartree = compute_hartree_tensor(problem, ρ; workspace)
        fock = compute_fock_tensor(problem, ρ; workspace)
        T = counter == 0 ? T0 : _solver_temperature(method.temperature, counter+1)
        new_ρ = _density_from_hamiltonian(
            problem, Utils._assemble_mean_field(problem, H0, hartree, fock);
            filling_frac = method.filling_frac, μ0 = method.μ,
            temperature = T
        )
        target = skip_project ? new_ρ : projection(deepcopy(new_ρ))
        error = norm(target - ρ)/normalization
        converged = error <= method.termwise_tol
        if !converged
            mixed_ρ = method.mix_frac == 1 ? new_ρ : method.mix_frac == 0 ? ρ : ρ+method.mix_frac*(new_ρ-ρ)
            ρ = skip_project ? mixed_ρ : projection(deepcopy(mixed_ρ))
            _check_particle_count(problem, ρ, method.filling_frac)
            skip_project || _density_entropy(ρ)
        end
        counter += 1
        push!(errors, error)
        _record_iteration!(history, problem, ρ, counter)
        logging && println("Iteration $counter: SCF RMS residual = $error")
    end
    return _iteration_result(ρ, converged, counter, errors, history)
end

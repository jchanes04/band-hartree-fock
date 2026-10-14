using ITensors, Parameters, LinearAlgebra
using ..BandHartreeFock
using ..BandHartreeFock: AbstractInteraction, HartreeTreatment, UniformMomentum, FoldedMomentum, MomentumGrid, OrderParameter
using .Utils
using .OrderParameters

# Preserve the ODA helper names while sharing thermal construction with SCF and DIIS.
const _oda_temperature = _solver_temperature
const _oda_density = _thermal_density

# Diagonalize the uniform mean-field Hamiltonian and propose its thermal density.
function iterate_ρ_tens_oda(
    hartree::FullTensor{N}, fock::FullTensor{N}, problem::HFProblem;
    filling_frac::Union{Nothing,Real} = nothing, μ0::Union{Nothing,Real} = nothing,
    temperature::Union{Nothing,Real,Function} = nothing
) where N
    HF_hamiltonian = Utils._assemble_mean_field(problem, problem.hamiltonian, hartree, fock)
    energies, wavefunctions = diagonalize_hamiltonian(problem, HF_hamiltonian)
    ρ = _oda_density(
        problem, energies, wavefunctions;
        filling_frac, μ0, temperature
    )
    return ρ, HF_hamiltonian
end

# Diagonalize the folded mean-field Hamiltonian and propose its thermal density.
function iterate_ρ_tens_oda(
    H0::FullFoldedTensor, hartree::FullFoldedTensor, fock::FullFoldedTensor,
    problem::HFProblem;
    filling_frac::Union{Nothing,Real} = nothing, μ0::Union{Nothing,Real} = nothing,
    temperature::Union{Nothing,Real,Function} = nothing
)
    HF = Utils._assemble_mean_field(problem, H0, hartree, fock)
    bands = diagonalize_folded_hamiltonian(problem, HF)
    rho = _oda_density(
        problem, bands.energies, bands.wavefunctions;
        filling_frac, μ0, temperature
    )
    return rho, HF
end

# E(rho + lambda*delta) - E(rho) = a*lambda + b*lambda^2/2.
# Include both endpoints; do not impose a nonzero minimum step.
# Minimize the quadratic line energy on the closed damping interval [0,1].
function _oda_fraction(a::Real,b::Real)
    isfinite(a) && isfinite(b) || throw(ArgumentError("Nonfinite ODA energy derivatives."))
    if b > 0
        return clamp(-a/b, 0.0, 1.0)
    end
    return a + b/2 < 0 ? 1.0 : 0.0
end

# Safeguard the quadratic damping proposal against the actual free-energy change.
function _finite_temperature_fraction(
    old::R, new::R, delta::R,
    a::Real, b::Real, T::Real, entropy_old::Real;
    on_failure=nothing
) where {R <: AbstractFullTensor}
    # The entropy is not quadratic in a mixture of densities. Safeguard the
    # quadratic ODA proposal against the actual free/grand-potential change.
    lambda = _oda_fraction(a, b)
    best_lambda = 0.0
    best_change = Inf
    best_entropy = entropy_old
    entropy_new = _density_entropy(new; context="ODA thermal proposal", on_failure)
    for trial in (lambda == 1 || lambda == 0 ? (1.0,) : (lambda, 1.0))
        trial_density = trial == 1 ? new : old + trial * delta
        entropy = trial == 1 ? entropy_new : _density_entropy(trial_density; context="ODA trial lambda=$trial", on_failure)
        change = a*trial + b*trial^2/2 + T*(entropy - entropy_old)
        if change < best_change
            best_lambda = trial
            best_change = change
            best_entropy = entropy
        end
    end
    allowance = 128eps(Float64) * max(1.0, abs(a), abs(b), T * abs(entropy_old))
    best_change <= allowance && return best_lambda, best_entropy
    # The finite-temperature SCF proposal is a descent direction for the free
    # energy. Backtracking handles cases where the full step overshoots.
    trial = 0.5best_lambda
    for _ in 1:50
        entropy = _density_entropy(old + trial * delta; context="ODA trial lambda=$trial", on_failure)
        change = a*trial + b*trial^2/2 + T*(entropy - entropy_old)
        change <= allowance && return trial, entropy
        trial /= 2
    end
    return 0.0, entropy_old
end

# Mix an SCF proposal and return its damping and linear interaction responses.
# E_grid = Tr[H0*(rho-rho_ref)] + Tr[(rho-rho_ref)*Sigma[rho-rho_ref]]/2.
# With no reference this is the original HF functional. The first directional
# derivative includes the fixed counterterm; dH and dF remain linear responses.
# Its derivative is H_MF. The common outer grid weight cancels in the line minimum.
# Multiplying E_grid by get_momentum_weight(grid) gives energy density (continuum)
# or energy per cell (lattice). HFResult.energies is currently unused.
function _oda_step(
    problem::HFProblem, old::R, new::R, HF::R;
    workspace::Union{Nothing, Utils.UniformRealInteractionWorkspace, Utils.FoldedRealInteractionWorkspace} = nothing,
    temperature::Real = 0.0, μ::Union{Nothing,Real} = nothing, entropy_old::Union{Nothing, Real} = nothing,
    on_failure=nothing
) where {R <: AbstractFullTensor}
    delta = new-old
    dH = compute_hartree_tensor(problem, delta; workspace)
    dF = compute_fock_tensor(problem, delta; workspace)
    a = real_inner(delta, HF)
    μ === nothing || !isfinite(μ) || (a -= μ * _density_trace(delta))
    b = real_inner(delta, dH) - real_inner(delta, dF)
    entropy = entropy_old
    if μ !== nothing && isinf(μ)
        lambda = 1.0 # Empty/full limiting grand-canonical ensemble.
        temperature > 0 && (entropy = _density_entropy(new; context="ODA thermal proposal", on_failure))
    elseif temperature > 0
        entropy_old === nothing && (entropy_old = _density_entropy(old; context="ODA initial density", on_failure))
        lambda, entropy = _finite_temperature_fraction(
            old, new, delta,
            a, b, temperature, entropy_old; on_failure
        )
    else
        lambda = _oda_fraction(a, b)
    end
    mixed = lambda == 1 ? new : lambda == 0 ? old : old + lambda * delta
    return (;rho = mixed, lambda, dH, dF, entropy)
end

# Preserve the internal callers' existing return conventions.
# Return the damped uniform density using the shared ODA step.
function mix_ρ_oda(
    problem::HFProblem, old::FullTensor, new::FullTensor, HF::FullTensor;
    kwargs...
)
    return _oda_step(problem, old, new, HF; kwargs...).rho
end
# Return the damped folded density, damping fraction, and interaction responses.
function mix_ρ_oda(
    problem::HFProblem, old::FullFoldedTensor, new::FullFoldedTensor, HF::FullFoldedTensor;
    kwargs...
)
    step = _oda_step(problem, old, new, HF; kwargs...)
    return step.rho, step.lambda, step.dH, step.dF
end

"""
    ODAMethod(; ρ0=nothing, filling_frac=nothing, μ=nothing, ...)

Optimal damping with exactly one of `filling_frac` or `μ` specified. An omitted
`ρ0` uses the noninteracting thermal density. Explicit densities must be
Hermitian with eigenvalues in [0,1], and have the requested particle count
when filling is fixed. Folded problems also accept a momentum-diagonal FullTensor.

`termwise_tol` (default 1e-9) bounds the RMS unmixed, projected SCF residual,
`norm(projection(ρ_SCF)-ρ)/sqrt(number_of_entries)`. Negative values disable
early termination. `max_iter` defaults to 60. `temperature` is a positive real
or an iteration-dependent function; the default is 0.001. At positive
temperature a free-energy descent safeguard supplements the quadratic energy
line minimum. Fixed-μ calculations include the grand-potential term -μ Tr(ρ).

`projection` defaults to `identity`. Other projections are postprocessing
operations and must preserve admissible densities and particle count. Their
interaction tensors are recomputed; arbitrary projections do not carry a
free-energy monotonicity guarantee.
"""
@with_kw struct ODAMethod{FuncType <: Function} <: HFMethod
    ρ0::Union{FullTensor, FullFoldedTensor, Nothing} = nothing
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Float64 = 1e-9
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::FuncType = identity
end

# Share the momentum-structure dispatch for the noninteracting Hamiltonian.
const _oda_h0 = _initial_hamiltonian
# Dispatch a uniform SCF proposal to its thermal density constructor.
_oda_propose(
    problem::HFProblem,
    H0::FullTensor,
    hartree::FullTensor,
    fock::FullTensor;
    kwargs...
) = iterate_ρ_tens_oda(hartree, fock, problem; kwargs...)
# Dispatch a folded SCF proposal to its thermal density constructor.
_oda_propose(
    problem::HFProblem,
    H0::FullFoldedTensor,
    hartree::FullFoldedTensor,
    fock::FullFoldedTensor;
    kwargs...
) = iterate_ρ_tens_oda(H0, hartree, fock, problem; kwargs...)

# Initialize an ODA density using the common solver structure checks.
function _oda_initial_density(problem::HFProblem, method::ODAMethod, H0::AbstractFullTensor, T::Real)
    return _initial_density(problem,method.ρ0,H0,T;filling_frac=method.filling_frac,μ=method.μ)
end

# Share particle-count validation and history sampling with SCF and DIIS.
const _oda_check_particle_count = _check_particle_count
const _oda_sample_points = _sample_points

# Run uniform or folded ODA with validated densities, cached interactions, and history.
function run_ODA(
    problem::HFProblem, method::ODAMethod;
    store_ρs::Union{Bool,Int}=false,
    store_order_params::Union{OrderParameterList,Tuple{OrderParameterList,Int},Nothing} = nothing,
    logging::Bool = true,
    failure_snapshot::Union{Nothing,AbstractString}=nothing
)
    (method.filling_frac === nothing) != (method.μ === nothing) || throw(ArgumentError("Specify exactly one of filling_frac or μ."))
    method.filling_frac === nothing || 0 <= method.filling_frac <= 1 || throw(ArgumentError("filling_frac must lie between 0 and 1."))
    method.μ === nothing || !isnan(method.μ) || throw(ArgumentError("Chemical potential cannot be NaN."))
    method.max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative."))
    isfinite(method.termwise_tol) || throw(ArgumentError("termwise_tol must be finite."))

    T0 = _oda_temperature(method.temperature, 1)
    H0 = _oda_h0(problem, problem.momentum_structure)
    ρ = _oda_initial_density(problem, method, H0, T0)
    failure_state = Ref((temperature=T0, iteration=0))
    on_failure = _density_failure_saver(problem, method, [ρ], failure_snapshot, failure_state)
    entropy = _density_entropy(ρ; context="ODA initial density", on_failure)
    _oda_check_particle_count(problem, ρ, method.filling_frac; context="ODA initial density", on_failure)

    workspace = Utils.interaction_workspace(problem)
    entries = sum(ρ_block -> prod(dim,inds(ρ_block)), ρ.tensors)
    normalization = sqrt(entries)
    projection = method.projection
    skip_project = projection === identity

    save_ρs = store_ρs === true || (store_ρs isa Int && store_ρs > 0)
    ρ_points = store_ρs === true ? nothing : _oda_sample_points(Int(store_ρs), method.max_iter)
    ρ_trace = save_ρs ? typeof(ρ)[] : nothing
    save_ρs && (ρ_points === nothing || 0 in ρ_points) && push!(ρ_trace,ρ)

    ops = store_order_params === nothing ? nothing : OrderParameter[(store_order_params isa Tuple ? store_order_params[1] : store_order_params)...]
    op_points = store_order_params isa Tuple ? _oda_sample_points(store_order_params[2],method.max_iter) : nothing
    columns = ops === nothing ? nothing : Vector{ComplexF64}[]
    ops === nothing ||
        (op_points !== nothing && !(0 in op_points)) ||
        push!(columns, ComplexF64[op(problem, ρ) for op in ops])

    errors = Float64[]
    counter = 0
    local error
    converged = false
    cache_valid = false
    local hartree, fock

    logging && println("Running ODA!")
    while counter < method.max_iter && !converged
        if !cache_valid
            hartree = compute_hartree_tensor(problem, ρ; workspace)
            fock = compute_fock_tensor(problem, ρ; workspace)
        end
        T = counter == 0 ? T0 : _oda_temperature(method.temperature, counter+1)
        failure_state[] = (temperature=T, iteration=counter+1)
        new_ρ, HF_hamiltonian = _oda_propose(
            problem, H0, hartree, fock;
            filling_frac = method.filling_frac, μ0 = method.μ,
            temperature = T
        )
        target = skip_project ? new_ρ : projection(deepcopy(new_ρ))
        # Assess the SCF equation before damping, not the size of the step.
        error = norm(target - ρ)/normalization
        converged = error <= method.termwise_tol
        lambda = 0.0
        if !converged
            step = _oda_step(
                problem, ρ, new_ρ, HF_hamiltonian;
                workspace,
                temperature=T, μ=method.μ,
                entropy_old=entropy, on_failure
            )
            # A user projection may mutate its argument. Keep the SCF proposal,
            # previous density, and recorded history independent of that call.
            ρ = skip_project ? step.rho : projection(deepcopy(step.rho))
            lambda = step.lambda
            _oda_check_particle_count(problem, ρ, method.filling_frac; context="ODA accepted iteration=$(counter+1)", on_failure)
            if skip_project
                hartree = hartree + lambda*step.dH
                fock = fock + lambda*step.dF
                entropy = step.entropy
                cache_valid = true
            else
                entropy = _density_entropy(ρ; context="ODA accepted iteration=$(counter+1)", on_failure)
                cache_valid = false
            end
        end

        counter += 1
        push!(errors, error)
        save_ρs && (ρ_points === nothing || counter in ρ_points) && push!(ρ_trace,ρ)
        ops === nothing ||
            (op_points !== nothing && !(counter in op_points)) ||
            push!(columns, ComplexF64[op(problem, ρ) for op in ops])

        logging && println("Iteration $counter: λ = $lambda, SCF RMS residual = $error")
    end
    op_values = ops === nothing ? nothing : isempty(columns) ? zeros(ComplexF64,length(ops),0) : reduce(hcat,columns)
    return HFResult(
        ρ_final=ρ,
        converged=converged,
        preloaded=false,
        n_iter=counter,
        errors=errors,
        energies=nothing,
        ρ_trace=ρ_trace,
        order_param_trace=op_values,
        order_params=ops
    )
end

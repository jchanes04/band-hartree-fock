using ITensors, LinearAlgebra
using .Utils
using .OrderParameters
import JLD2

# Numeric blocks retain their row order explicitly, independently of ITensor IDs.
function _numeric_density(ρ::AbstractFullTensor)
    return [(matrix=Utils._operator_matrix(block, Utils._operator_row_inds(block)),
        row_dimensions=map(dim, Utils._operator_row_inds(block)),
        row_tags=map(i -> string(tags(i)), Utils._operator_row_inds(block)))
        for block in ρ.tensors]
end

# Convert inputs only on failure; diagnostics add no copies on the normal path.
function _density_failure_saver(problem, method, inputs, path, state)
    path === nothing && return nothing
    inputs = copy(inputs) # DIIS advances its history vector in place.
    return function (density, context, err)
        folding = problem.cache.momentum_folding
        layout = folding === nothing ? nothing : (
            folding_map=folding.folding_map, unfolding_map=folding.unfolding_map,
            RBZ_points=folding.RBZ_points, RBZ_fold_to_m=folding.RBZ_fold_to_m)
        options = Dict(string(name) => (getfield(method, name) isa Function ?
            repr(getfield(method, name)) : getfield(method, name))
            for name in fieldnames(typeof(method)) if name ∉ (:ρ0, :preload_history))
        mkpath(dirname(abspath(path)))
        JLD2.jldsave(path; schema_version=1, context, error=sprint(showerror, err),
            temperature=state[].temperature, iteration=state[].iteration,
            solver=string(nameof(typeof(method))), solver_options=options,
            input_densities=_numeric_density.(inputs), offending_density=_numeric_density(density),
            momentum_gridpoints=collect(get_momentum_gridpoints(problem.settings.momentum_grid)),
            momentum_layout=layout, density_type=string(typeof(density)))
    end
end

# Validate settings common to the three iterative Hartree-Fock solvers.
function _check_iteration_settings(method::HFMethod)
    (method.filling_frac === nothing) != (method.μ === nothing) || throw(ArgumentError("Specify exactly one of filling_frac or μ."))
    method.filling_frac === nothing || 0 <= method.filling_frac <= 1 || throw(ArgumentError("filling_frac must lie between 0 and 1."))
    method.μ === nothing || !isnan(method.μ) || throw(ArgumentError("Chemical potential cannot be NaN."))
    method.max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative."))
    isfinite(method.termwise_tol) || throw(ArgumentError("termwise_tol must be finite."))
    return nothing
end

# Allocate optional density and order-parameter histories using ODA's sampling convention.
function _iteration_history(problem::HFProblem, ρ::AbstractFullTensor, max_iter::Integer;
    store_ρs::Union{Bool,Int}=false,
    store_order_params::Union{OrderParameterList,Tuple{OrderParameterList,Int},Nothing}=nothing)
    save_ρs = store_ρs === true || (store_ρs isa Int && store_ρs > 0)
    ρ_points = store_ρs === true ? nothing : _sample_points(Int(store_ρs),max_iter)
    ρ_trace = save_ρs ? typeof(ρ)[] : nothing
    ops = store_order_params === nothing ? nothing : OrderParameter[(store_order_params isa Tuple ? store_order_params[1] : store_order_params)...]
    op_points = store_order_params isa Tuple ? _sample_points(store_order_params[2],max_iter) : nothing
    columns = ops === nothing ? nothing : Vector{ComplexF64}[]
    history = (;ρ_points,ρ_trace,ops,op_points,columns)
    _record_iteration!(history,problem,ρ,0)
    return history
end

# Record only requested iterations without exposing stored densities to later mutation.
function _record_iteration!(history::NamedTuple, problem::HFProblem, ρ::AbstractFullTensor, iteration::Integer)
    history.ρ_trace === nothing || (history.ρ_points !== nothing && !(iteration in history.ρ_points)) || push!(history.ρ_trace,ρ)
    history.ops === nothing || (history.op_points !== nothing && !(iteration in history.op_points)) || push!(history.columns,ComplexF64[op(problem,ρ) for op in history.ops])
    return nothing
end

# Assemble the common result fields from completed iterations and optional histories.
function _iteration_result(ρ::AbstractFullTensor, converged::Bool, counter::Integer, errors::Vector{Float64}, history::NamedTuple)
    op_values = history.ops === nothing ? nothing : isempty(history.columns) ? zeros(ComplexF64,length(history.ops),0) : reduce(hcat,history.columns)
    return HFResult(ρ_final=ρ,converged=converged,preloaded=false,n_iter=counter,
        errors=errors,energies=nothing,ρ_trace=history.ρ_trace,
        order_param_trace=op_values,order_params=history.ops)
end

# Initialize or fold an explicit density and check its block structure and index spaces.
function _initial_density(problem::HFProblem, ρ0::Union{Nothing,AbstractFullTensor}, H0::AbstractFullTensor, T::Real;
    filling_frac::Union{Nothing,Real}=nothing, μ::Union{Nothing,Real}=nothing)
    ρ0 === nothing && return get_noninteracting_state(problem;filling_frac,μ0=μ,temperature=T)
    ρ = H0 isa FullFoldedTensor && ρ0 isa FullTensor ? fold_full_tensor(problem,ρ0) : ρ0
    typeof(ρ) === typeof(H0) || throw(ArgumentError("Initial density has the wrong momentum structure."))
    length(ρ.tensors) == length(H0.tensors) || throw(DimensionMismatch("Initial density has the wrong number of blocks."))
    for (ρ_block,H_block) in zip(ρ.tensors,H0.tensors)
        issetequal(inds(ρ_block),inds(H_block)) || throw(ArgumentError("Initial density indices differ from the Hamiltonian."))
    end
    return ρ
end

# Build a thermal density from sorted uniform bands at the requested filling.
function _density_from_hamiltonian(problem::HFProblem, hamiltonian::FullTensor;
    filling_frac::Union{Nothing,Real}=nothing, μ0::Union{Nothing,Real}=nothing, temperature::Union{Nothing,Real,Function}=nothing)
    energies,wavefunctions = diagonalize_hamiltonian(problem,hamiltonian)
    return _thermal_density(problem,energies,wavefunctions;filling_frac,μ0,temperature)
end

# Build a thermal density from ragged folded bands at the requested filling.
function _density_from_hamiltonian(problem::HFProblem, hamiltonian::FullFoldedTensor;
    filling_frac::Union{Nothing,Real}=nothing, μ0::Union{Nothing,Real}=nothing, temperature::Union{Nothing,Real,Function}=nothing)
    bands = diagonalize_folded_hamiltonian(problem,hamiltonian)
    return _thermal_density(problem,bands.energies,bands.wavefunctions;filling_frac,μ0,temperature)
end

# Return independent operator blocks with the same momentum representation as a template.
_operator_blocks(template::FullTensor{N}, blocks::Vector{ITensor}) where N = FullTensor{N}(blocks)
# Return independent folded operator blocks with the template's momentum representation.
_operator_blocks(template::FullFoldedTensor, blocks::Vector{ITensor}) = FullFoldedTensor(tensors=blocks)

# Mix with nonnegative endpoint weights rather than subtracting nearly equal
# densities. Exact endpoints also preserve their stored values and ownership.
function _convex_density(old::R, new::R, fraction::Real) where {R<:AbstractFullTensor}
    return fraction == 0 ? old : fraction == 1 ? new : (1-fraction)*old + fraction*new
end

# Resolve the temperature value or schedule and require a finite positive result.
function _solver_temperature(temperature::Union{Nothing, Real, Function}, iteration::Integer)
    T = temperature === nothing ? 0.001 : temperature isa Real ? Float64(temperature) : Float64(temperature(iteration))
    isfinite(T) && T > 0 || throw(ArgumentError("Solver temperature must be finite and positive."))
    return T
end

# Construct the thermal SCF density at fixed filling or chemical potential.
# filling_frac counts occupied orbital states. Multiply the density trace by
# get_momentum_weight(grid) for continuum density or lattice electrons per cell.
function _thermal_density(
    problem::HFProblem, energies::AbstractVector{<:AbstractVector{<:Real}}, wavefunctions::Vector{ITensor};
    filling_frac::Union{Nothing,Real} = nothing, μ0::Union{Nothing,Real} = nothing,
    temperature::Union{Nothing,Real,Function} = nothing
)
    T = _solver_temperature(temperature, 1)
    if filling_frac === nothing
        μ0 === nothing && throw(ArgumentError("Supply filling_frac or μ0."))
        μ = Float64(μ0)
    else
        0 <= filling_frac <= 1 || throw(ArgumentError("filling_frac must lie between 0 and 1."))
        μ = find_μ(energies, filling_frac * sum(length, energies); T)
    end
    isnan(μ) && throw(ArgumentError("Chemical potential cannot be NaN."))
    occupations = [[n_F(E,μ,T) for E in Ek] for Ek in energies]
    return construct_density_matrix_tensor(problem, wavefunctions, occupations)
end

# Sum the physical particle count across all density blocks.
function _density_trace(ρ::AbstractFullTensor)
    return sum(
        real(tr(Utils._operator_matrix(ρ_block, Utils._operator_row_inds(ρ_block))))
        for ρ_block in ρ.tensors
    )
end

# This is -S, the entropy contribution to the free energy divided by T.
# Evaluate negative fermionic entropy while checking density occupation bounds.
const DENSITY_OCCUPATION_TOL = 1e-10

# Keep callbacks optional and preserve the original validation exception type.
function _density_validation(f::Function, ρ; context="Density", on_failure=nothing)
    try
        return f()
    catch err
        if on_failure !== nothing
            try
                on_failure(ρ, context, err)
            catch save_error
                @warn "Could not save density validation failure" exception=(save_error, catch_backtrace())
            end
        end
        err isa ArgumentError && throw(ArgumentError("$context: $(err.msg)"))
        rethrow()
    end
end

function _density_entropy(ρ::AbstractFullTensor; context="Density entropy", on_failure=nothing)
    return _density_validation(ρ; context, on_failure) do
        result = 0.0
        for (block, ρ_block) in enumerate(ρ.tensors)
            M = Utils._operator_matrix(ρ_block, Utils._operator_row_inds(ρ_block))
            isapprox(M, M'; atol=1e-12, rtol=1e-10) || throw(ArgumentError(
                "Density block $block (dimension $(size(M,1))) is not Hermitian; Hermiticity error=$(norm(M-M'))."))
            all(isfinite, M) || throw(ArgumentError("Density block $block contains nonfinite entries."))
            eigenvalues = eigvals(Hermitian((M + M')/2))
            lo, hi = extrema(eigenvalues)
            -DENSITY_OCCUPATION_TOL <= lo && hi <= 1+DENSITY_OCCUPATION_TOL || throw(ArgumentError(
                "Density block $block (dimension $(size(M,1))) eigenvalue range [$lo, $hi] must lie in [0,1] (tolerance=$DENSITY_OCCUPATION_TOL)."))
            for x in eigenvalues
                x = clamp(x, 0.0, 1.0)
                result += x == 0 || x == 1 ? 0.0 : x * log(x) + (1-x) * log1p(-x)
            end
        end
        return result
    end
end

# Use the original Hamiltonian for uniform momentum.
_initial_hamiltonian(problem::HFProblem,::UniformMomentum) = problem.hamiltonian
# Fold the original Hamiltonian into the reduced Brillouin zone.
_initial_hamiltonian(problem::HFProblem,::FoldedMomentum) = fold_full_tensor(problem,problem.hamiltonian)
# Require a fixed-filling density to retain the requested particle count.
function _check_particle_count(problem::HFProblem, ρ::AbstractFullTensor, filling::Union{Nothing,Real}; context="Density particle count", on_failure=nothing)
    return _density_validation(ρ; context, on_failure) do
        filling === nothing && return nothing
        target = filling * get_num_gridpoints(problem.settings.momentum_grid) * prod(dim, values(problem.settings.iorbs))
        actual = _density_trace(ρ)
        isapprox(actual, target; atol=1e-8, rtol=1e-10) || throw(ArgumentError("Density/projection particle count=$actual, expected=$target."))
        return nothing
    end
end

# Select unique iteration numbers for a requested history sample count.
_sample_points(count::Integer, max_iter::Integer) = count <= 0 ? Int[] : count == 1 ? [0] : unique(round.(Int,LinRange(0,max_iter,count)))


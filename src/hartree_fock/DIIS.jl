using ITensors, Parameters, LinearAlgebra
using ..BandHartreeFock
using .Utils
using .OrderParameters

# Pack residual blocks into a canonical vector without carrying tensor metadata into dot products.
function _pack_diis_residual(
    residual::R, template::R;
    layouts::AbstractVector = _diis_layouts(template)
) where {R <: AbstractFullTensor}
    length(residual.tensors) == length(template.tensors) || throw(DimensionMismatch("Residual block counts differ."))
    
    num_entries = sum(block -> prod(dim, inds(block)), template.tensors)
    packed = Vector{ComplexF64}(undef, num_entries)
    offset = 1
    for (block, layout) in zip(residual.tensors, layouts)
        _pack_diis_block!(packed, offset, block, layout)
        offset += layout.block_size^2
    end
    return packed
end

# Cache canonical operator indices and dimensions once for each momentum block.
function _diis_layouts(template::AbstractFullTensor)
    return [begin
        irows = Utils._operator_row_inds(block)
        row_dims = map(dim, irows)
        (;
            operator_indices = (irows..., prime.(irows)...),
            row_dims,
            block_size = prod(row_dims)
        )
    end for block in template.tensors]
end

# Pack one residual behind a function barrier specialized on its cached index layout.
function _pack_diis_block!(packed::Vector{ComplexF64}, offset::Int, block::ITensor, layout::NamedTuple)
    values = vec(Array(block, layout.operator_indices...))
    copyto!(packed, offset, values, 1, length(values))
    return nothing
end

# Construct the real Pulay Gram matrix from packed residuals using BLAS dot products.
function _diis_gram(residuals::AbstractVector{<:AbstractVector{<:Number}})
    history_length = length(residuals)
    gram_mat = Matrix{Float64}(undef, history_length, history_length)
    for col in 1:history_length, row in 1:col
        overlap = real(dot(residuals[row], residuals[col]))
        gram_mat[row, col] = gram_mat[col, row] = overlap
    end
    return gram_mat
end

# Canonically pack tensor residuals before forming their Pulay Gram matrix.
function _diis_gram(residuals::AbstractVector{R}) where {R <: AbstractFullTensor}
    isempty(residuals) && return zeros(0,0)
    
    layouts = _diis_layouts(first(residuals))
    return _diis_gram([
        _pack_diis_residual(residual, first(residuals); layouts)
        for residual in residuals
    ])
end

# Solve the constrained Pulay system with real coefficients and a rank-deficient fallback.
function _diis_coefficients(
    gram::AbstractMatrix{<:Real},
    system::Matrix{Float64} = zeros(size(gram, 1)+1, size(gram, 1)+1),
    rhs::Vector{Float64} = zeros(size(gram, 1)+1);
    residual_vectors::Union{Nothing, AbstractVector{<:AbstractVector{<:Number}}} = nothing
)
    history_length = size(gram, 1)
    history_length > 0 || throw(ArgumentError("DIIS history cannot be empty."))
    size(gram,2) == history_length || throw(DimensionMismatch("Pulay Gram matrix must be square."))
    size(system) == (history_length+1,history_length+1) || throw(DimensionMismatch("Wrong Pulay system dimensions."))
    length(rhs) == history_length+1 || throw(DimensionMismatch("Wrong Pulay right-hand-side dimension."))
    all(isfinite,gram) || throw(ArgumentError("DIIS residual overlaps must be finite."))
    
    scale = maximum(abs, gram)
    fill!(system, 0.0)
    fill!(rhs, 0.0)
    for col in 1:history_length, row in 1:history_length
        system[row, col] = scale == 0 ? 0.0 : gram[row, col]/scale
    end
    system[1:history_length, end] .= -1.0
    system[end, 1:history_length] .= -1.0
    rhs[end] = -1.0

    if residual_vectors !== nothing
        length(residual_vectors) == history_length || throw(DimensionMismatch("Residual and Gram history lengths differ."))
        
        singular_values = svdvals(system)
        # Solve against the residuals themselves when overlaps lose precision.
        # This avoids squaring the condition number in nearly dependent histories.
        if minimum(singular_values) <= sqrt(eps(Float64))*maximum(singular_values)
            return _diis_residual_coefficients(residual_vectors)
        end
    end
    # Preserve small but resolvable history directions in nonsingular systems.
    # Truncating the Gram system at 1e-12 discards residual directions at 1e-6,
    # since forming overlaps squares their relative singular values.
    factorization = lu(system; check=false)
    if issuccess(factorization)
        solution = factorization \ rhs
    else
        # Identical or zero histories need a minimum-norm singular solve.
        decomposition = svd!(system)
        cutoff = length(rhs) * eps(Float64) * maximum(decomposition.S)
        transformed_rhs = decomposition.U' * rhs
        for idx in eachindex(transformed_rhs)
            transformed_rhs[idx] = decomposition.S[idx] > cutoff ? transformed_rhs[idx]/decomposition.S[idx] : 0.0
        end
        solution = decomposition.V * transformed_rhs
    end
    coefficients = solution[1:history_length]
    coefficient_sum = sum(coefficients)
    if !all(isfinite, coefficients) || abs(coefficient_sum) <= eps(Float64)
        fill!(coefficients,0.0)
        coefficients[end] = 1.0
    else
        coefficients ./= coefficient_sum
    end
    return coefficients
end

# Solve the real constrained least-squares problem directly for nearly dependent residual histories.
function _diis_residual_coefficients(residual_vectors::AbstractVector{<:AbstractVector{<:Number}})
    history_length = length(residual_vectors)
    history_length > 0 || throw(ArgumentError("DIIS history cannot be empty."))
    history_length == 1 && return ones(1)
    latest = last(residual_vectors)
    entries = length(latest)
    entries > 0 || throw(ArgumentError("Residual vectors cannot be empty."))
    all(vector -> length(vector) == entries,residual_vectors) || throw(DimensionMismatch("Residual vector lengths differ."))
    
    differences = Matrix{Float64}(undef, 2entries, history_length-1)
    rhs = Vector{Float64}(undef, 2entries)
    for entry in 1:entries
        rhs[entry] = -real(latest[entry])
        rhs[entries + entry] = -imag(latest[entry])
        for col in 1:history_length-1
            difference = residual_vectors[col][entry] - latest[entry]
            differences[entry, col] = real(difference)
            differences[entries+entry, col] = imag(difference)
        end
    end
    # Eliminate the last coefficient so sum(c)=1 holds independently of rank.
    # Splitting real/imaginary equations enforces real Hamiltonian weights.
    rank_tolerance = max(size(differences)...) * eps(Float64)
    rhs_norm = norm(rhs)
    factorization = qr!(differences, ColumnNorm())
    triangular = factorization.R
    decomposition = svd(triangular)
    # Resolve rank relative to both the history differences and the residual
    # being corrected, so almost identical histories cannot amplify roundoff.
    cutoff = rank_tolerance * max(maximum(decomposition.S), rhs_norm)
    projected_rhs = (factorization.Q' * rhs)[1:size(triangular, 1)]
    transformed_rhs = decomposition.U' * projected_rhs
    for idx in eachindex(transformed_rhs)
        transformed_rhs[idx] = decomposition.S[idx] > cutoff ? transformed_rhs[idx]/decomposition.S[idx] : 0.0
    end
    pivoted_weights = decomposition.V * transformed_rhs
    weights = similar(pivoted_weights)
    weights[factorization.p] = pivoted_weights
    coefficients = [weights; 1 - sum(weights)]
    coefficient_sum = sum(coefficients)
    if !all(isfinite, coefficients) || abs(coefficient_sum) <= eps(Float64)
        fill!(coefficients, 0.0)
        coefficients[end] = 1.0
    else
        coefficients ./= coefficient_sum
    end
    return coefficients
end

# Compute a dense commutator behind a function barrier, converting real operands when needed.
function _diis_commutator!(result::Matrix{ComplexF64}, hamiltonian::AbstractMatrix{<:Number}, density::AbstractMatrix{<:Number})
    H_matrix = eltype(hamiltonian) <: Complex ? hamiltonian : complex.(hamiltonian)
    ρ_matrix = eltype(density) <: Complex ? density : complex.(density)
    mul!(result, H_matrix, ρ_matrix)
    mul!(result, ρ_matrix, H_matrix, -1.0, 1.0)
    return nothing
end

# Compute [H,ρ] with two BLAS products and reusable buffers for each block size.
function _diis_residual(
    hamiltonian::R, ρ::R,
    buffers::Dict{Int,Matrix{ComplexF64}} = Dict{Int,Matrix{ComplexF64}}();
    layouts::AbstractVector = _diis_layouts(hamiltonian)
) where {R <: AbstractFullTensor}
    length(hamiltonian.tensors) == length(ρ.tensors) || throw(DimensionMismatch("Hamiltonian and density block counts differ."))
    blocks = Vector{ITensor}(undef, length(ρ.tensors))
    for (block_idx, (H_block, ρ_block, layout)) in enumerate(zip(hamiltonian.tensors, ρ.tensors, layouts))
        blocks[block_idx] = _diis_residual_block(H_block, ρ_block, layout, buffers)
    end
    return _operator_blocks(ρ, blocks)
end

# Form one residual block using a cached layout and dimension-specific BLAS scratch storage.
function _diis_residual_block(hamiltonian::ITensor, density::ITensor, layout::NamedTuple, buffers::Dict{Int, Matrix{ComplexF64}})
    block_size = layout.block_size
    H_matrix = reshape(
        Array(hamiltonian, layout.operator_indices...),
        block_size, block_size
    )
    ρ_matrix = reshape(
        Array(density, layout.operator_indices...),
        block_size, block_size
    )
    residual_matrix = get!(buffers, block_size) do
        zeros(ComplexF64, block_size, block_size)
    end
    _diis_commutator!(residual_matrix, H_matrix, ρ_matrix)
    return ITensor(
        reshape(residual_matrix, layout.row_dims..., layout.row_dims...),
        layout.operator_indices...
    )
end

# Extrapolate indexed Hamiltonian blocks with real Pulay weights in numeric arrays.
function _diis_extrapolate(
    hamiltonians::AbstractVector{R}, coefficients::AbstractVector{<:Real};
    layouts::AbstractVector = _diis_layouts(last(hamiltonians))
) where {R <: AbstractFullTensor}
    length(hamiltonians) == length(coefficients) || throw(DimensionMismatch("Hamiltonian and coefficient counts differ."))
    length(hamiltonians) == 1 && return first(hamiltonians)
    
    template = last(hamiltonians)
    blocks = Vector{ITensor}(undef, length(template.tensors))
    for block_idx in eachindex(blocks)
        blocks[block_idx] = _diis_extrapolated_block(hamiltonians, coefficients, block_idx, layouts[block_idx])
    end
    return _operator_blocks(template, blocks)
end

# Accumulate one Hamiltonian block directly into numeric storage using its cached layout.
function _diis_extrapolated_block(hamiltonians::AbstractVector{<:AbstractFullTensor},
    coefficients::AbstractVector{<:Real}, block_idx::Int, layout::NamedTuple)
    reference_matrix = reshape(Array(last(hamiltonians).tensors[block_idx],layout.operator_indices...),layout.block_size,layout.block_size)
    extrapolated_matrix = ComplexF64.(reference_matrix)
    # Pulay weights sum to one. Subtract the common Hamiltonian before applying
    # weights, rather than cancelling large weighted copies of the bare bands.
    for idx in 1:length(hamiltonians)-1
        hamiltonian,coefficient = hamiltonians[idx],coefficients[idx]
        matrix = reshape(Array(hamiltonian.tensors[block_idx],layout.operator_indices...),layout.block_size,layout.block_size)
        _accumulate_diis_matrix!(extrapolated_matrix,coefficient,matrix,reference_matrix)
    end
    # Real weights preserve Hermiticity analytically; remove accumulation roundoff.
    extrapolated_matrix = (extrapolated_matrix+extrapolated_matrix')/2
    return ITensor(reshape(extrapolated_matrix,layout.row_dims...,layout.row_dims...),layout.operator_indices...)
end

# Add a weighted Hamiltonian difference without allocating the difference matrix.
function _accumulate_diis_matrix!(result::Matrix{ComplexF64}, coefficient::Real,
    matrix::AbstractMatrix{<:Number}, reference::AbstractMatrix{<:Number})
    result .+= coefficient .* (matrix .- reference)
    return nothing
end

# Add a weighted numeric block without boxing individual coefficients.
function _accumulate_diis_matrix!(result::Matrix{ComplexF64}, coefficient::Real, matrix::AbstractMatrix{<:Number})
    result .+= coefficient .* matrix
    return nothing
end

# Shift retained residual overlaps and compute only the new Pulay row and column.
function _advance_diis_history!(
    ρ_history::Vector{R}, residuals::Vector{R}, hamiltonians::Vector{R},
    gram_mat::Matrix{Float64}, ρ::R, residual::R, hamiltonian::R;
    residual_vectors::Union{Nothing, Vector{Vector{ComplexF64}}} = nothing,
    template::R = ρ, layouts::Union{Nothing, AbstractVector} = nothing
) where {R <: AbstractFullTensor}
    history_length = length(ρ_history)
    for idx in 1:history_length-1
        ρ_history[idx] = ρ_history[idx+1]
        residuals[idx] = residuals[idx+1]
        hamiltonians[idx] = hamiltonians[idx+1]
        residual_vectors === nothing || (residual_vectors[idx] = residual_vectors[idx+1])
    end
    for col in 1:history_length-1, row in 1:history_length-1
        gram_mat[row, col] = gram_mat[row+1, col+1]
    end
    ρ_history[end] = ρ
    residuals[end] = residual
    hamiltonians[end] = hamiltonian
    if residual_vectors !== nothing
        residual_vectors[end] = _pack_diis_residual(
            residual, template;
            layouts = layouts === nothing ? _diis_layouts(template) : layouts
        )
    end
    for idx in 1:history_length
        overlap = residual_vectors === nothing ?
            real_inner(residuals[idx], residual) :
            real(dot(residual_vectors[idx], last(residual_vectors)))
        gram_mat[idx, end] = gram_mat[end, idx] = overlap
    end
    return nothing
end

# Perform a standalone Pulay extrapolation and thermal density update for either momentum structure.
function iterate_ρ_tens_diis(
    problem::HFProblem, ρ_history::AbstractVector{R},
    resid_history::AbstractVector{R}, HF_hamiltonian_history::AbstractVector{R};
    filling_frac::Union{Nothing, Real} = nothing, μ0::Union{Nothing, Real} = nothing,
    temperature::Union{Nothing, Real, Function} = nothing
) where {R <: AbstractFullTensor}
    history_length = length(ρ_history)
    history_length > 0 || throw(ArgumentError("DIIS history cannot be empty."))
    length(resid_history) == length(HF_hamiltonian_history) == history_length || throw(DimensionMismatch("DIIS histories have different lengths."))
    
    residual_vectors = [_pack_diis_residual(residual, first(resid_history)) for residual in resid_history]
    coefficients = _diis_coefficients(_diis_gram(residual_vectors); residual_vectors)
    hamiltonian = _diis_extrapolate(HF_hamiltonian_history, coefficients)
    ρ = _density_from_hamiltonian(problem, hamiltonian; filling_frac, μ0, temperature)
    return ρ, hamiltonian
end

"""
    DIISMethod(; preload_history, filling_frac=nothing, μ=nothing, ...)

Pulay extrapolation of mean-field Hamiltonians with real, sum-to-one weights
minimizing the projected thermal SCF residual, including occupation errors.
Supply at least `history_length` densities (default 6); the most recent are
used. Folded problems accept either uniform or folded preload densities.
Exactly one of `filling_frac` or `μ` is required. `termwise_tol` bounds the
RMS projected thermal SCF residual at the accepted density and its update
temperature, rather than a commutator or extrapolated-step norm. The final
permitted update is checked too. Negative tolerances disable early stopping.
`projection` defaults to `identity`. Nearly dependent histories use a direct
residual least-squares solve to avoid precision loss from forming overlaps.
Cached eigensystems refresh historical occupations when temperature changes.
"""
@with_kw struct DIISMethod{FuncType <: Function, TensType <: AbstractFullTensor} <: HFMethod
    filling_frac::Union{Real, Nothing} = nothing
    μ::Union{Real, Nothing} = nothing
    termwise_tol::Float64 = 1e-9
    history_length::Int64 = 6
    preload_history::Vector{TensType}
    max_iter::Int64 = 60
    temperature::Union{Real, Nothing, Function} = nothing
    projection::FuncType = identity
end

# Cache sorted uniform bands so temperature changes only require new occupations.
_diis_bands(problem::HFProblem, hamiltonian::FullTensor) = diagonalize_hamiltonian(problem, hamiltonian)

# Cache sorted ragged folded bands with the same representation as uniform DIIS bands.
function _diis_bands(problem::HFProblem, hamiltonian::FullFoldedTensor)
    bands = diagonalize_folded_hamiltonian(problem, hamiltonian)
    return bands.energies, bands.wavefunctions
end

# Construct the projected SCF target from a cached eigensystem at the current temperature.
function _diis_target(
    problem::HFProblem, method::DIISMethod,
    bands::Tuple{Vector{Vector{Float64}}, Vector{ITensor}}, temperature::Real
)
    density = _thermal_density(
        problem, bands[1], bands[2];
        filling_frac = method.filling_frac, μ0 = method.μ, temperature
    )
    return method.projection === identity ? density : method.projection(deepcopy(density))
end

# Refresh all historical SCF residuals at one common temperature without rediagonalizing Hamiltonians.
function _refresh_diis_residuals!(
    problem::HFProblem, method::DIISMethod, densities::Vector{R},
    bands_history::AbstractVector{<:Tuple}, residuals::Vector{R},
    residual_vectors::Vector{Vector{ComplexF64}}, gram::Matrix{Float64},
    template::R, layouts::AbstractVector, temperature::Real
) where {R <: AbstractFullTensor}
    for idx in eachindex(densities)
        residuals[idx] = _diis_target(problem, method, bands_history[idx], temperature) - densities[idx]
        residual_vectors[idx] = _pack_diis_residual(residuals[idx], template; layouts)
    end
    gram .= _diis_gram(residual_vectors)
    return nothing
end

# Run uniform or folded DIIS with cached interactions and convergence checked at each accepted density.
function run_DIIS(
    problem::HFProblem, method::DIISMethod;
    store_ρs::Union{Bool, Int} = false,
    store_order_params::Union{OrderParameterList, Tuple{OrderParameterList, Int}, Nothing} = nothing,
    logging::Bool = true,
    validate_densities::Bool = false,
    failure_snapshot::Union{Nothing,AbstractString}=nothing
)
    _check_iteration_settings(method)
    history_length = method.history_length
    history_length > 0 || throw(ArgumentError("history_length must be positive."))
    length(method.preload_history) >= history_length || throw(ArgumentError("DIIS requires at least $history_length preloaded densities."))
    
    T0 = _solver_temperature(method.temperature, 1)
    H0 = _initial_hamiltonian(problem, problem.momentum_structure)
    ρ_history = typeof(H0)[
        _initial_density(problem, ρ, H0, T0; filling_frac = method.filling_frac, μ = method.μ)
        for ρ in method.preload_history[end-history_length+1:end]
    ]
    failure_state = Ref((temperature=T0, iteration=0))
    on_failure = _density_failure_saver(problem, method, ρ_history, failure_snapshot, failure_state)
    for (sample, ρ) in enumerate(ρ_history)
        original_sample = length(method.preload_history)-history_length+sample
        context = "DIIS preload sample=$original_sample"
        _density_entropy(ρ; context, on_failure)
        _check_particle_count(problem, ρ, method.filling_frac; context, on_failure)
    end
    ρ = last(ρ_history)
    history = _iteration_history(problem,ρ,method.max_iter;store_ρs,store_order_params)
    method.max_iter == 0 && return _iteration_result(ρ, false, 0, Float64[], history)
    
    workspace = Utils.interaction_workspace(problem)
    layouts = _diis_layouts(H0)
    hamiltonians = typeof(H0)[]
    for ρ_entry in ρ_history
        hartree = compute_hartree_tensor(problem, ρ_entry; workspace)
        fock = compute_fock_tensor(problem, ρ_entry; workspace)
        hamiltonian = Utils._assemble_mean_field(problem, H0, hartree, fock)
        push!(hamiltonians, hamiltonian)
    end
    bands_history = [_diis_bands(problem, hamiltonian) for hamiltonian in hamiltonians]
    targets = [_diis_target(problem, method, bands, T0) for bands in bands_history]
    residuals = [target - density for (target, density) in zip(targets, ρ_history)]
    residual_vectors = [_pack_diis_residual(residual, H0; layouts) for residual in residuals]
    gram = _diis_gram(residual_vectors)
    pulay_system = zeros(history_length + 1, history_length + 1)
    pulay_rhs = zeros(history_length + 1)
    
    normalization = sqrt(sum(ρ_block -> prod(dim, inds(ρ_block)), ρ.tensors))
    projection = method.projection
    skip_project = projection === identity
    errors = Float64[]
    counter = 0
    converged = false
    previous_T = T0
    target = last(targets)
    error = norm(last(residuals))/normalization

    logging && println("Running DIIS!")
    while counter < method.max_iter && !converged
        T = counter == 0 ? T0 : _solver_temperature(method.temperature, counter+1)
        failure_state[] = (temperature=T, iteration=counter+1)
        if counter == 0 && error <= method.termwise_tol
            converged = true
        else
            if T != previous_T
                _refresh_diis_residuals!(
                    problem, method, ρ_history,
                    bands_history, residuals,
                    residual_vectors, gram, H0, layouts, T
                )
                target = last(residuals) + ρ
            end
            coefficients = _diis_coefficients(gram, pulay_system, pulay_rhs; residual_vectors)
            hamiltonian = _diis_extrapolate(hamiltonians, coefficients; layouts)
            new_ρ = history_length == 1 ?
                target :
                _density_from_hamiltonian(
                    problem,hamiltonian;
                    filling_frac = method.filling_frac,
                    μ0 = method.μ,
                    temperature = T
                )
            # The one-entry target is already projected; do not project it twice.
            ρ = history_length == 1 || skip_project ? new_ρ : projection(deepcopy(new_ρ))
            context = "DIIS accepted iteration=$(counter+1)"
            _check_particle_count(problem, ρ, method.filling_frac; context, on_failure)
            (validate_densities || !skip_project) && _density_entropy(ρ; context, on_failure)
            hartree = compute_hartree_tensor(problem, ρ; workspace)
            fock = compute_fock_tensor(problem, ρ; workspace)
            hamiltonian = Utils._assemble_mean_field(problem, H0, hartree, fock)
            # Check the accepted density at this iteration's temperature,
            # including the final allowed update. Cache its SCF proposal.
            bands = _diis_bands(problem, hamiltonian)
            target = _diis_target(problem, method, bands, T)
            residual = target - ρ
            error = norm(residual)/normalization
            converged = error <= method.termwise_tol
            # No new history is needed after convergence or the last update.
            if counter+1 < method.max_iter && !converged
                _advance_diis_history!(
                    ρ_history, residuals, hamiltonians,
                    gram, ρ, residual, hamiltonian;
                    residual_vectors, template = H0, layouts
                )
                for idx in 1:history_length-1
                    bands_history[idx] = bands_history[idx+1]
                end
                bands_history[end] = bands
            end
        end
        previous_T = T
        counter += 1
        push!(errors, error)
        _record_iteration!(history, problem, ρ, counter)
        logging && println("Iteration $counter: SCF RMS residual = $error")
    end
    return _iteration_result(ρ, converged, counter, errors, history)
end

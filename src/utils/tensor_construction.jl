using ITensors, Parameters, LinearAlgebra
using ..BandHartreeFock
using ..BandHartreeFock: CentralInteraction, AbstractInteraction

# Form a Hermitian Gram matrix using one BLAS triangle, then materialize its
# conjugate. HERK uses roughly half the work of a general matrix product.
function _density_gram!(density::StridedMatrix{T}, weighted::StridedMatrix{T}) where {T<:Union{ComplexF32,ComplexF64}}
    BLAS.herk!('U', 'N', one(real(T)), weighted, zero(real(T)), density)
    return _copy_density_triangle!(density)
end

# Retain support for real and other numeric wavefunction/buffer types.
function _density_gram!(density::AbstractMatrix, weighted::AbstractMatrix)
    mul!(density, weighted, weighted')
    return _copy_density_triangle!(density)
end

function _copy_density_triangle!(density::AbstractMatrix)
    for col in axes(density,2)
        density[col,col] = real(density[col,col])
        for row in col+1:size(density,1)
            density[row,col] = conj(density[col,row])
        end
    end
    return density
end

# Reconstruct one density block from occupied eigenvectors using optional buffers.
function _density_block(
    wavefunction::ITensor, occupations::AbstractVector{<:Real}, irows::Tuple{Vararg{Index}};
    buffers::Union{Nothing,Tuple{AbstractMatrix{<:Complex},AbstractMatrix{<:Complex}}}=nothing
)
    iband = uniqueind(wavefunction, irows)
    iband === nothing && throw(ArgumentError("Wavefunction must have one band index in addition to its physical indices."))
    length(occupations) == dim(iband) || throw(DimensionMismatch("Occupation and band dimensions differ."))

    row_dims = map(dim, irows)
    wavefunction_matrix = reshape(Array(wavefunction, irows..., iband), prod(row_dims), dim(iband))
    # Unprimed/primed indices are matrix row/column: rho[a,b] = <c_b^dagger c_a>.
    # Physical occupations give rho=W*W' with W=U*sqrt(n), preserving Hermiticity
    # explicitly. Keep the existing general contraction for signed input weights.
    gram = all(x -> x >= 0, occupations)
    weights = gram ? sqrt.(occupations) : occupations
    if buffers === nothing
        weighted_wavefunctions = wavefunction_matrix .* reshape(weights, 1, length(weights))
        density_matrix = similar(weighted_wavefunctions, size(wavefunction_matrix,1), size(wavefunction_matrix,1))
    else
        weighted_wavefunctions, density_matrix = buffers
        weighted_wavefunctions .= wavefunction_matrix .* reshape(weights, 1, length(weights))
    end
    gram ? _density_gram!(density_matrix, weighted_wavefunctions) :
        mul!(density_matrix, weighted_wavefunctions, wavefunction_matrix')
    return ITensor(reshape(density_matrix,row_dims...,row_dims...),irows...,prime.(irows)...)
end

"""
    construct_density_matrix_tensor(problem, wavefunctions, occupations; folded=nothing)

Reconstruct density blocks in the representation of the supplied eigenvectors.
The default follows the problem's momentum structure. Set `folded=false` to
construct an original-grid `FullTensor` even for a folded problem, or
`folded=true` for a `FullFoldedTensor`. Folding requires a `FoldedMomentum`
problem. The eigenvectors and occupations must use the requested representation.
"""
function construct_density_matrix_tensor(
    problem::HFProblem, wavefunctions::Vector{ITensor}, occupations::Vector{Vector{Float64}};
    folded::Union{Bool, Nothing}=nothing
)
    structure = _fetch_folded(problem, folded) ? problem.momentum_structure : UniformMomentum()
    return _construct_density_matrix_tensor(problem, wavefunctions, occupations, structure)
end

# Reconstruct uniform density blocks from eigenvectors and band occupations.
function _construct_density_matrix_tensor(
    problem::HFProblem{D,N}, wavefunctions::Vector{ITensor}, occupations::Vector{Vector{Float64}},
    ::UniformMomentum
) where {D,N}
    num_momenta = get_num_gridpoints(problem.settings.momentum_grid)
    length(wavefunctions) == length(occupations) == num_momenta || throw(DimensionMismatch("Wavefunction/occupation/momentum block counts differ."))

    iorbs = Tuple(values(problem.settings.iorbs))
    orbital_dim = prod(dim, iorbs)
    buffers = (zeros(ComplexF64, orbital_dim, orbital_dim),zeros(ComplexF64, orbital_dim, orbital_dim))
    return FullTensor{N}([
        _density_block(wavefunction, occupation, iorbs;buffers)
        for (wavefunction, occupation) in zip(wavefunctions, occupations)
    ])
end

# Reconstruct folded density blocks while reusing buffers for each block size.
function _construct_density_matrix_tensor(
    problem::HFProblem, wavefunctions::Vector{ITensor}, occupations::Vector{Vector{Float64}},
    ::FoldedMomentum
)
    folding_indices = get_folding_indices(problem)
    length(wavefunctions) == length(occupations) == length(folding_indices) || throw(DimensionMismatch("Wavefunction/occupation/RBZ block counts differ."))

    iorbs = Tuple(values(problem.settings.iorbs))
    # Avoid reallocating buffers unnecessarily
    buffers_by_block_size = Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64}}}()
    return FullFoldedTensor(tensors=[begin
        block_size = dim(ifold) * prod(dim, iorbs)
        buffers = get!(buffers_by_block_size, block_size) do
            (zeros(ComplexF64, block_size, block_size), zeros(ComplexF64, block_size, block_size))
        end
        _density_block(wavefunction, occupation, (ifold, iorbs...); buffers)
    end for (wavefunction, occupation, ifold) in zip(wavefunctions, occupations, folding_indices)])
end

# Create independent zero operator blocks with the input momentum structure.
zero_full_tensor(T::FullTensor{N}) where N = FullTensor{N}([0*t for t in T.tensors])
# Create independent zero operator blocks with the input momentum structure.
zero_full_tensor(T::FullFoldedTensor) = FullFoldedTensor(tensors=[0*t for t in T.tensors])

# Pack one uniform density block into reusable real and imaginary source buffers.
function _pack_uniform_block!(active_workspace::UniformRealInteractionWorkspace, momentum_idx::Integer, entries::AbstractVector{<:Number})
    # ITensor's backend is not encoded in its type. Enter a function specialized
    # on the actual numeric array so individual coefficients are never boxed.
    for entry_idx in eachindex(entries)
        column = _packed_column(active_workspace.plan, entry_idx, 1, length(entries))
        active_workspace.source_real[momentum_idx,column] = real(entries[entry_idx])
        active_workspace.source_imag[momentum_idx,column] = imag(entries[entry_idx])
    end
    return nothing
end

# Compute uniform Fock blocks with packed densities and BLAS multiplication.
# Convolve every orbital entry, including coherences; solvers use H0+hartree-fock.
function compute_fock_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, ρ::FullTensor{N};
    workspace::Union{Nothing, UniformRealInteractionWorkspace, FoldedRealInteractionWorkspace} = nothing
) where {
    D,N,MG,
    P <: RealMomentumInteraction,
    HT,
    MS <: UniformMomentum
}
    active_workspace = workspace === nothing ? interaction_workspace(problem) : workspace
    _check_workspace(problem, ρ, active_workspace)

    iorbs = active_workspace.orbital_indices
    orbital_dims = map(dim,iorbs)
    for (momentum_idx, ρ_block) in enumerate(ρ.tensors)
        entries = vec(Array(ρ_block,iorbs...,prime.(iorbs)...))
        _pack_uniform_block!(active_workspace, momentum_idx, entries)
    end

    _multiply_interaction!(active_workspace, problem.interaction.values, get_momentum_weight(problem.settings.momentum_grid))
    fock_blocks = Vector{ITensor}(undef, length(ρ.tensors))
    for momentum_idx in eachindex(fock_blocks)
        fock_array = [let column = _packed_column(active_workspace.plan, entry, 1, prod(orbital_dims)^2)
            complex(active_workspace.result_real[momentum_idx,column], active_workspace.result_imag[momentum_idx,column])
        end for entry in 1:prod(orbital_dims)^2]
        fock_blocks[momentum_idx] = ITensor(reshape(fock_array, orbital_dims..., orbital_dims...), iorbs..., prime.(iorbs)...)
    end
    return FullTensor{N}(fock_blocks)
end

# Compute folded Fock blocks by scattering, multiplying, and gathering transfer channels.
function compute_fock_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, ρ::FullFoldedTensor;
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG,
    P <: RealMomentumInteraction,
    HT,
    MS <: FoldedMomentum
}
    active_workspace = workspace === nothing ? interaction_workspace(problem) : workspace
    _check_workspace(problem, ρ, active_workspace)

    iorbs = active_workspace.orbital_indices
    orbital_dims = map(dim, iorbs)
    orbital_dim = prod(orbital_dims)
    density_arrays = _folded_density_arrays(ρ, active_workspace)
    fill!(active_workspace.source_real, 0.0)
    fill!(active_workspace.source_imag, 0.0)
    for (channel_idx, terms) in enumerate(active_workspace.folding.sources),
        (momentum_idx, kr_idx, source_fold_row, source_fold_col) in terms

        for orbital_col in 1:orbital_dim, orbital_row in 1:orbital_dim
            packed_col = _packed_column(active_workspace.plan, orbital_row + (orbital_col-1)*orbital_dim, channel_idx, orbital_dim^2)
            density_entry = density_arrays[kr_idx][source_fold_row, source_fold_col, orbital_row, orbital_col]
            active_workspace.source_real[momentum_idx, packed_col] += real(density_entry)
            active_workspace.source_imag[momentum_idx, packed_col] += imag(density_entry)
        end
    end
    _multiply_interaction!(active_workspace,problem.interaction.values, get_momentum_weight(problem.settings.momentum_grid))

    folding_indices = active_workspace.folding.folding_indices
    fock_blocks = Vector{ITensor}(undef, length(folding_indices))
    for (kr_idx, ifold) in enumerate(folding_indices)
        fold_dim = dim(ifold)
        fock_array = zeros(ComplexF64, fold_dim, fold_dim, orbital_dim, orbital_dim)
        for orbital_col in 1:orbital_dim, orbital_row in 1:orbital_dim,
            fold_col in 1:fold_dim, fold_row in 1:fold_dim

            channel_idx = active_workspace.folding.output_channels[kr_idx][fold_row, fold_col]
            packed_col = _packed_column(active_workspace.plan, orbital_row + (orbital_col-1)*orbital_dim, channel_idx, orbital_dim^2)
            momentum_idx = active_workspace.folding.RBZ_momentum_indices[kr_idx][fold_row]
            fock_array[fold_row, fold_col, orbital_row, orbital_col] = complex(active_workspace.result_real[momentum_idx, packed_col], active_workspace.result_imag[momentum_idx, packed_col])
        end
        fock_blocks[kr_idx] = ITensor(
            reshape(fock_array, fold_dim, fold_dim, orbital_dims..., orbital_dims...),
            ifold, ifold', iorbs..., prime.(iorbs)...
        )
    end
    return FullFoldedTensor(tensors=fock_blocks)
end

# Return zero Fock blocks when the interaction is absent.
function compute_fock_tensor(
    problem::HFProblem{D,N,MG,P}, ρ::Union{FullTensor,FullFoldedTensor};
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {D, N, MG, P <: NoInteraction}
    return zero_full_tensor(ρ)
end

# Return zero Hartree blocks when Hartree contributions are disabled.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT}, ρ::Union{FullTensor,FullFoldedTensor};
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG, P,
    HT <: NoHartree
}
    return zero_full_tensor(ρ)
end

# Cancel uniform Hartree contributions with the neutralizing background.
# This convention cancels the entire q=0 Hartree channel, also for orbital
# interactions. Use FullHartree with reference_density for a fixed background.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, ρ::FullTensor;
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG,
    P <: RealMomentumInteraction,
    HT <: NeutralizingBackground,
    MS <: UniformMomentum
}
    return zero_full_tensor(ρ)
end

# Return zero Hartree blocks when the interaction is absent.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT}, ρ::Union{FullTensor,FullFoldedTensor};
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG,
    P <: NoInteraction,
    HT <: Union{FullHartree,NeutralizingBackground}
}
    return zero_full_tensor(ρ)
end

# Trace orbital indices to obtain the charge at each uniform momentum.
function compute_n_tens(problem::HFProblem, ρ::FullTensor)
    iorbs = Tuple(values(problem.settings.iorbs))
    orbital_dim = prod(dim,iorbs)
    return [
        tr(reshape(Array(density_block, iorbs..., prime.(iorbs)...), orbital_dim, orbital_dim))
        for density_block in ρ.tensors
    ]
end

# Trace orbital indices to obtain the charge matrix in each folded block.
function compute_n_tens(problem::HFProblem, ρ::FullFoldedTensor)
    iorbs = Tuple(values(problem.settings.iorbs))
    orbital_dim = prod(dim, iorbs)
    folding_indices = get_folding_indices(problem)
    length(ρ.tensors) == length(folding_indices) || throw(DimensionMismatch("Wrong number of RBZ density blocks."))

    return [begin
        fold_dim = dim(ifold)
        density_array = reshape(
            Array(ρ_block, ifold, ifold', iorbs..., prime.(iorbs)...),
            fold_dim, fold_dim, orbital_dim, orbital_dim
        )
        charge_matrix = zeros(ComplexF64, fold_dim, fold_dim)
        for orbital_idx in 1:orbital_dim, fold_col in 1:fold_dim, fold_row in 1:fold_dim
            charge_matrix[fold_row, fold_col] += density_array[fold_row, fold_col, orbital_idx, orbital_idx]
        end
        ITensor(charge_matrix, ifold, ifold')
    end for (ρ_block, ifold) in zip(ρ.tensors,folding_indices)]
end

# Compute uniform Hartree blocks from the total orbital-traced density.
# For a scalar interaction, Hartree is V(0)*n times the orbital identity.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, ρ::FullTensor{N};
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG,
    P <: Union{CentralInteraction,MomentumConservingInteraction},
    HT <: FullHartree,
    MS <: UniformMomentum
}
    num_momenta = get_num_gridpoints(problem.settings.momentum_grid)
    length(ρ.tensors) == num_momenta || throw(DimensionMismatch("Wrong number of momentum density blocks."))

    iorbs = Tuple(values(problem.settings.iorbs))
    density = sum(compute_n_tens(problem, ρ)) * get_momentum_weight(problem.settings.momentum_grid)
    orbital_delta = mapreduce(iorb -> delta(iorb, iorb'), *, iorbs)
    return FullTensor{N}([
        (problem.interaction.values[momentum_idx, momentum_idx] * density) * orbital_delta
        for momentum_idx in 1:num_momenta
    ])
end

# Compute folded Hartree blocks from charge sums for each transfer channel.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, ρ::FullFoldedTensor;
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace} = nothing
) where {
    D, N, MG,
    P <: Union{CentralInteraction,MomentumConservingInteraction},
    HT <: Union{FullHartree,NeutralizingBackground},
    MS <: FoldedMomentum
}
    active_workspace = workspace === nothing ? interaction_workspace(problem) : workspace
    _check_workspace(problem, ρ, active_workspace)
    active_workspace isa FoldedRealInteractionWorkspace || throw(ErrorException("Invalid uniform workspace in folded function"))

    iorbs = active_workspace.orbital_indices
    orbital_dims = map(dim, iorbs)
    orbital_dim = prod(orbital_dims)
    density_arrays = _folded_density_arrays(ρ, active_workspace)
    # Each channel's charge is independent of output momentum.
    channel_charge = zeros(ComplexF64, length(active_workspace.folding.sources))
    for (channel_idx, terms) in enumerate(active_workspace.folding.sources),
        (_, kr_idx, source_fold_row, source_fold_col) in terms,
        orbital_idx in 1:orbital_dim

        channel_charge[channel_idx] += density_arrays[kr_idx][source_fold_row, source_fold_col, orbital_idx, orbital_idx]
    end
    weight = get_momentum_weight(problem.settings.momentum_grid)
    folding_indices = active_workspace.folding.folding_indices
    # Folding retains the original grid's integration weight.
    hartree_blocks = Vector{ITensor}(undef, length(folding_indices))
    for (kr_idx, ifold) in enumerate(folding_indices)
        fold_dim = dim(ifold)
        hartree_array = zeros(ComplexF64, fold_dim, fold_dim, orbital_dim, orbital_dim)
        for fold_col in 1:fold_dim, fold_row in 1:fold_dim
            # A uniform background cancels only the q=0 charge channel.
            HT <: NeutralizingBackground && fold_row == fold_col && continue
            row_momentum_idx = active_workspace.folding.RBZ_momentum_indices[kr_idx][fold_row]
            col_momentum_idx = active_workspace.folding.RBZ_momentum_indices[kr_idx][fold_col]
            channel_idx = active_workspace.folding.output_channels[kr_idx][fold_row, fold_col]
            hartree_entry = problem.interaction.values[row_momentum_idx, col_momentum_idx] * channel_charge[channel_idx] * weight
            for orbital_idx in 1:orbital_dim
                hartree_array[fold_row, fold_col, orbital_idx, orbital_idx] = hartree_entry
            end
        end
        hartree_blocks[kr_idx] = ITensor(
            reshape(hartree_array, fold_dim, fold_dim, orbital_dims..., orbital_dims...),
            ifold, ifold', iorbs..., prime.(iorbs)...
        )
    end
    return FullFoldedTensor(tensors=hartree_blocks)
end

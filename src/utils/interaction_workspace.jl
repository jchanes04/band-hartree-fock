using LinearAlgebra, ITensors

# Workspaces belong to a single solve. Numeric buffers are reused, while every
# returned ITensor owns its data (history and cached interactions cannot alias).
# For real interactions, the real interaction times complex density matrix
# easily splits into two parts, so we store the parts separately and use
# fast real-valued matrix BLAS routines under the hood.
struct UniformRealInteractionWorkspace{I}
    orbital_indices::I
    source_real::Matrix{Float64}
    source_imag::Matrix{Float64}
    result_real::Matrix{Float64}
    result_imag::Matrix{Float64}
end

struct FoldedRealInteractionWorkspace{I, F<:MomentumFolding}
    orbital_indices::I
    folding::F
    source_real::Matrix{Float64}
    source_imag::Matrix{Float64}
    result_real::Matrix{Float64}
    result_imag::Matrix{Float64}
end

# Allocate per-solve interaction buffers for the problem's momentum structure.
function interaction_workspace(problem::HFProblem)
    problem.interaction isa Union{CentralInteraction,MomentumConservingInteraction} || return nothing
    problem.momentum_structure isa FoldedMomentum && return _folded_interaction_workspace(problem)
    orbs = Tuple(values(problem.settings.iorbs))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    width = prod(dim,orbs)^2
    return UniformRealInteractionWorkspace(orbs, zeros(nk,width), zeros(nk,width), zeros(nk,width), zeros(nk,width))
end

# Allocate numeric buffers referencing the cached folding interaction geometry.
function _folded_interaction_workspace(problem::HFProblem)
    orbs = Tuple(values(problem.settings.iorbs))
    get_folding_indices(problem)
    folding = problem.cache.momentum_folding
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    width = prod(dim,orbs)^2 * length(folding.sources)
    return FoldedRealInteractionWorkspace(orbs, folding, zeros(nk,width), zeros(nk,width), zeros(nk,width), zeros(nk,width))
end

# Verify that uniform density blocks and interaction buffers belong to this problem.
function _check_workspace(problem::HFProblem, rho::FullTensor, w::UniformRealInteractionWorkspace)
    w.orbital_indices == Tuple(values(problem.settings.iorbs)) || throw(ArgumentError("Workspace has different orbital indices."))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    length(rho.tensors) == nk == size(w.source_real,1) || throw(DimensionMismatch("Density/workspace momentum block counts differ."))
    size(problem.interaction.values) == (nk,nk) || throw(DimensionMismatch("Interaction matrix has the wrong dimensions."))
    return nothing
end

# Verify that folded density blocks and the cached folding geometry remain compatible.
function _check_workspace(problem::HFProblem, rho::FullFoldedTensor, w::FoldedRealInteractionWorkspace)
    w.orbital_indices == Tuple(values(problem.settings.iorbs)) || throw(ArgumentError("Workspace has different orbital indices."))
    w.folding === problem.cache.momentum_folding || throw(ArgumentError("Folding changed; construct a new interaction workspace."))
    length(rho.tensors) == length(w.folding.folding_indices) || throw(DimensionMismatch("Density has the wrong number of RBZ blocks."))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    size(problem.interaction.values) == (nk,nk) || throw(DimensionMismatch("Interaction matrix has the wrong dimensions."))
    return nothing
end

# Convert folded densities to concrete arrays in canonical fold and orbital order.
function _folded_density_arrays(rho::FullFoldedTensor, w::FoldedRealInteractionWorkspace)
    orbs = w.orbital_indices
    b = prod(dim,orbs)
    return [Array{ComplexF64,4}(reshape(Array(t,f,f',orbs...,prime.(orbs)...),dim(f),dim(f),b,b))
        for (t,f) in zip(rho.tensors,w.folding.folding_indices)]
end

# Apply the normalized interaction matrix to packed real and imaginary densities.
function _multiply_interaction!(w::Union{UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace}, V::AbstractMatrix{<:Real})
    # Homogeneous real operands dispatch to BLAS, unlike mixed real/complex
    # products on some Julia/BLAS combinations.
    scale = inv(size(V,1))
    mul!(w.result_real,V,w.source_real,scale,0.0)
    mul!(w.result_imag,V,w.source_imag,scale,0.0)
    return nothing
end

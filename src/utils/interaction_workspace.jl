using LinearAlgebra, ITensors

# Workspaces belong to a single solve. Numeric buffers are reused, while every
# returned ITensor owns its data (history and cached interactions cannot alias).
# For real interactions, the real interaction times complex density matrix
# easily splits into two parts, so we store the parts separately and use
# fast real-valued matrix BLAS routines under the hood.
struct UniformRealInteractionWorkspace{I,P}
    orbital_indices::I
    plan::P
    source_real::Matrix{Float64}
    source_imag::Matrix{Float64}
    result_real::Matrix{Float64}
    result_imag::Matrix{Float64}
end

struct FoldedRealInteractionWorkspace{I, F<:MomentumFolding,P}
    orbital_indices::I
    folding::F
    plan::P
    source_real::Matrix{Float64}
    source_imag::Matrix{Float64}
    result_real::Matrix{Float64}
    result_imag::Matrix{Float64}
end

# Allocate per-solve interaction buffers for the problem's momentum structure.
function interaction_workspace(problem::HFProblem)
    problem.interaction isa RealMomentumInteraction || return nothing
    problem.momentum_structure isa FoldedMomentum && return _folded_interaction_workspace(problem)
    orbs = Tuple(values(problem.settings.iorbs))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    width = prod(dim,orbs)^2
    plan = _interaction_plan(problem.interaction, orbs, 1)
    return UniformRealInteractionWorkspace(orbs, plan, zeros(nk,width), zeros(nk,width), zeros(nk,width), zeros(nk,width))
end

# Allocate numeric buffers referencing the cached folding interaction geometry.
function _folded_interaction_workspace(problem::HFProblem)
    orbs = Tuple(values(problem.settings.iorbs))
    get_folding_indices(problem)
    folding = problem.cache.momentum_folding
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    width = prod(dim,orbs)^2 * length(folding.sources)
    plan = _interaction_plan(problem.interaction, orbs, length(folding.sources))
    return FoldedRealInteractionWorkspace(orbs, folding, plan, zeros(nk,width), zeros(nk,width), zeros(nk,width), zeros(nk,width))
end

# Verify that uniform density blocks and interaction buffers belong to this problem.
function _check_workspace(problem::HFProblem, rho::FullTensor, w::UniformRealInteractionWorkspace)
    w.orbital_indices == Tuple(values(problem.settings.iorbs)) || throw(ArgumentError("Workspace has different orbital indices."))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    length(rho.tensors) == nk == size(w.source_real,1) || throw(DimensionMismatch("Density/workspace momentum block counts differ."))
    _check_interaction_plan(problem.interaction, w.plan, nk)
    return nothing
end

# Verify that folded density blocks and the cached folding geometry remain compatible.
function _check_workspace(problem::HFProblem, rho::FullFoldedTensor, w::FoldedRealInteractionWorkspace)
    w.orbital_indices == Tuple(values(problem.settings.iorbs)) || throw(ArgumentError("Workspace has different orbital indices."))
    w.folding === problem.cache.momentum_folding || throw(ArgumentError("Folding changed; construct a new interaction workspace."))
    length(rho.tensors) == length(w.folding.folding_indices) || throw(DimensionMismatch("Density has the wrong number of RBZ blocks."))
    nk = get_num_gridpoints(problem.settings.momentum_grid)
    _check_interaction_plan(problem.interaction, w.plan, nk)
    return nothing
end

struct OrbitalInteractionPlan{I}
    orbital_indices::I
    active_states::Vector{Int}
    packed_columns::Matrix{Int}
    pair_states::Vector{Tuple{Int,Int}}
    pair_ranges::Vector{UnitRange{Int}}
end

_interaction_plan(::Union{CentralInteraction,MomentumConservingInteraction}, orbs, channels) = nothing

function _interaction_plan(interaction::OrbitalInteraction, orbs, channels)
    selected = Tuple(values(interaction.orbital_indices))
    positions = map(i -> findfirst(==(i), orbs), selected)
    all(!isnothing, positions) || throw(ArgumentError("Interaction indices do not belong to this problem."))
    selected_linear = LinearIndices(map(dim, selected))
    active = [selected_linear[map(p -> state[p], positions)...] for state in CartesianIndices(map(dim, orbs))]
    active = vec(active)
    b, na = length(active), prod(dim, selected)
    columns = Matrix{Int}(undef, b^2, channels)
    pairs, ranges = Tuple{Int,Int}[], UnitRange{Int}[]
    entries_by_pair = [Int[] for _ in 1:na*(na+1)÷2]
    for col in 1:b, row in 1:b
        left,right = minmax(active[row],active[col])
        push!(entries_by_pair[left + right*(right-1)÷2], row+(col-1)*b)
    end
    offset = 0
    # Symmetric state pairs share a matrix and a single BLAS batch. Spectator
    # coherences and momentum-transfer channels become multiple right-hand sides.
    for right in 1:na, left in 1:right
        start = offset + 1
        for channel in 1:channels, entry in entries_by_pair[left+right*(right-1)÷2]
            offset += 1
            columns[entry, channel] = offset
        end
        push!(pairs, (left,right))
        push!(ranges, start:offset)
    end
    return OrbitalInteractionPlan(interaction.orbital_indices, active, columns, pairs, ranges)
end

_packed_column(::Nothing, entry, channel, width) = entry + (channel-1)*width
_packed_column(plan::OrbitalInteractionPlan, entry, channel, width) = plan.packed_columns[entry,channel]

function _check_interaction_plan(interaction::Union{CentralInteraction,MomentumConservingInteraction}, ::Nothing, nk)
    size(interaction.values) == (nk,nk) || throw(DimensionMismatch("Interaction matrix has the wrong dimensions."))
end

function _check_interaction_plan(interaction::OrbitalInteraction, plan::OrbitalInteractionPlan, nk)
    interaction.orbital_indices == plan.orbital_indices || throw(ArgumentError("Workspace uses different interaction indices."))
    na = prod(dim, values(interaction.orbital_indices))
    size(interaction.values) == (nk,nk,na,na) || throw(DimensionMismatch("Interaction table has the wrong dimensions."))
end

_check_interaction_plan(interaction, plan, nk) = throw(ArgumentError("Workspace uses a different interaction kind."))

function _multiply_interaction!(w, V::Array{Float64,4}, weight::Real)
    for ((a,b), columns) in zip(w.plan.pair_states, w.plan.pair_ranges)
        matrix = @view V[:,:,a,b]
        mul!(@view(w.result_real[:,columns]), matrix, @view(w.source_real[:,columns]), weight, 0.0)
        mul!(@view(w.result_imag[:,columns]), matrix, @view(w.source_imag[:,columns]), weight, 0.0)
    end
    return nothing
end

# Convert folded densities to concrete arrays in canonical fold and orbital order.
function _folded_density_arrays(rho::FullFoldedTensor, w::FoldedRealInteractionWorkspace)
    orbs = w.orbital_indices
    b = prod(dim,orbs)
    return [Array{ComplexF64,4}(reshape(Array(t,f,f',orbs...,prime.(orbs)...),dim(f),dim(f),b,b))
        for (t,f) in zip(rho.tensors,w.folding.folding_indices)]
end

# Apply the momentum integration weight to every packed density entry.
function _multiply_interaction!(w::Union{UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace}, V::AbstractMatrix{<:Real}, weight::Real)
    # Homogeneous real operands dispatch to BLAS, unlike mixed real/complex
    # products on some Julia/BLAS combinations.
    mul!(w.result_real,V,w.source_real,weight,0.0)
    mul!(w.result_imag,V,w.source_imag,weight,0.0)
    return nothing
end

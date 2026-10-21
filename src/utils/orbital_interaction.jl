# Hartree traces only spectator orbitals, leaving a charge for each selected
# state. Exchange uses the shared packed kernels, with a BLAS batch per pair.
function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, rho::FullTensor{N};
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace}=nothing
) where {D,N,MG,P<:OrbitalInteraction,HT<:FullHartree,MS<:UniformMomentum}
    w = workspace === nothing ? interaction_workspace(problem) : workspace
    _check_workspace(problem, rho, w)
    orbs = w.orbital_indices
    dims = map(dim, orbs)
    b = prod(dims)
    na = size(problem.interaction.values,3)
    charge = zeros(ComplexF64, na)
    for block in rho.tensors
        matrix = reshape(Array(block, orbs..., prime.(orbs)...), b, b)
        _accumulate_orbital_charge!(charge, matrix, w.plan.active_states)
    end
    weight = get_momentum_weight(problem.settings.momentum_grid)
    # q=0 is common to all momenta, so compute the orbital field once.
    field = (@view problem.interaction.values[1,1,:,:]) * charge * weight
    matrix = zeros(ComplexF64,b,b)
    for orb in 1:b
        matrix[orb,orb] = field[w.plan.active_states[orb]]
    end
    return FullTensor{N}([ITensor(reshape(copy(matrix),dims...,dims...),orbs...,prime.(orbs)...)
        for _ in rho.tensors])
end

function _accumulate_orbital_charge!(charge, matrix::AbstractMatrix{T}, active) where T
    for orb in eachindex(active)
        charge[active[orb]] += matrix[orb,orb]
    end
    return nothing
end

function compute_hartree_tensor(
    problem::HFProblem{D,N,MG,P,HT,MS}, rho::FullFoldedTensor;
    workspace::Union{Nothing,UniformRealInteractionWorkspace,FoldedRealInteractionWorkspace}=nothing
) where {D,N,MG,P<:OrbitalInteraction,HT<:Union{FullHartree,NeutralizingBackground},MS<:FoldedMomentum}
    w = workspace === nothing ? interaction_workspace(problem) : workspace
    _check_workspace(problem, rho, w)
    orbs = w.orbital_indices
    dims = map(dim, orbs)
    b = prod(dims)
    active = w.plan.active_states
    arrays = _folded_density_arrays(rho,w)
    charge = zeros(ComplexF64,size(problem.interaction.values,3),length(w.folding.sources))
    for (channel, terms) in enumerate(w.folding.sources), (_,kr,row,col) in terms, orb in 1:b
        charge[active[orb],channel] += arrays[kr][row,col,orb,orb]
    end
    weight = get_momentum_weight(problem.settings.momentum_grid)
    blocks = Vector{ITensor}(undef,length(w.folding.folding_indices))
    field = zeros(ComplexF64,size(charge,1))
    for (kr,fold) in enumerate(w.folding.folding_indices)
        nf = dim(fold)
        result = zeros(ComplexF64,nf,nf,b,b)
        for col in 1:nf, row in 1:nf
            HT <: NeutralizingBackground && row == col && continue
            k = w.folding.RBZ_momentum_indices[kr][row]
            kp = w.folding.RBZ_momentum_indices[kr][col]
            channel = w.folding.output_channels[kr][row,col]
            mul!(field, @view(problem.interaction.values[k,kp,:,:]), @view(charge[:,channel]), weight, 0.0)
            for orb in 1:b
                result[row,col,orb,orb] = field[active[orb]]
            end
        end
        blocks[kr] = ITensor(reshape(result,nf,nf,dims...,dims...),fold,fold',orbs...,prime.(orbs)...)
    end
    return FullFoldedTensor(tensors=blocks)
end

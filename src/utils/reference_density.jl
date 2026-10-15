"""
    filled_band_reference(hamiltonian::FullTensor, settings::ProblemSettings; noccupied::Integer)

Construct the projector onto the lowest `noccupied` bands of the original
Hamiltonian at every momentum. Unlike a global `filling_frac`, this fixes the
occupied band count separately in each block. The result is a uniform
`FullTensor` suitable for `HFProblem(reference_density=...)`, including folded
problems. A cutoff inside a degenerate eigenspace selects the eigenvectors
returned by the Hermitian eigensolver; choose a complete degenerate subspace
when a symmetry-preserving reference is required.
"""
function filled_band_reference(
    hamiltonian::FullTensor{N}, settings::ProblemSettings{D,N}; noccupied::Integer
) where {D,N}
    irows = Tuple(values(settings.iorbs))
    row_dims = map(dim, irows)
    block_size = prod(row_dims)
    0 <= noccupied <= block_size || throw(ArgumentError(
        "noccupied must lie between 0 and $block_size."
    ))
    length(hamiltonian.tensors) == get_num_gridpoints(settings.momentum_grid) ||
        throw(DimensionMismatch("Hamiltonian has the wrong number of momentum blocks."))
    expected_indices = (irows..., prime.(irows)...)
    blocks = [begin
        issetequal(inds(block), expected_indices) || throw(ArgumentError(
            "Hamiltonian indices differ from the problem's orbital indices."
        ))
        matrix = _hermitian_matrix(block, irows)
        all(isfinite, matrix) || throw(ArgumentError("Hamiltonian entries must be finite."))
        vectors = _hermitian_eigen!(matrix).vectors[:, 1:noccupied]
        projector = vectors * vectors'
        ITensor(reshape(projector, row_dims..., row_dims...), irows..., prime.(irows)...)
    end for block in hamiltonian.tensors]
    return FullTensor{N}(blocks)
end

# References are physical densities, but need not have the target particle count.
function _validate_reference_blocks(reference::AbstractFullTensor, template::AbstractFullTensor)
    length(reference.tensors) == length(template.tensors) || throw(DimensionMismatch(
        "Reference density has the wrong number of momentum blocks."
    ))
    for (block, template_block) in zip(reference.tensors, template.tensors)
        issetequal(inds(block), inds(template_block)) || throw(ArgumentError(
            "Reference density indices differ from the Hamiltonian."
        ))
        rows = _operator_row_inds(template_block)
        matrix = _operator_matrix(block, rows)
        all(isfinite, matrix) || throw(ArgumentError("Reference density entries must be finite."))
        values = eigvals(_hermitian_matrix(block, rows))
        all(x -> -1e-10 <= x <= 1+1e-10, values) || throw(ArgumentError(
            "Reference density eigenvalues must lie in [0,1]."
        ))
    end
    return reference
end

# Normalize a copied reference to this problem's momentum representation once.
function _prepare_reference_density(problem::HFProblem)
    reference = problem.reference_density
    if reference isa FullTensor
        typeof(reference) === typeof(problem.hamiltonian) || throw(ArgumentError(
            "Reference density has the wrong momentum structure."
        ))
        _validate_reference_blocks(reference, problem.hamiltonian)
        return problem.momentum_structure isa FoldedMomentum ?
            fold_full_tensor(problem, reference) : reference
    end
    problem.momentum_structure isa FoldedMomentum || throw(ArgumentError(
        "A folded reference density requires folded momentum."
    ))
    template = fold_full_tensor(problem, problem.hamiltonian)
    length(reference.tensors) == length(template.tensors) || throw(DimensionMismatch(
        "Reference density has the wrong number of folded momentum blocks."
    ))
    iorbs = Tuple(values(problem.settings.iorbs))
    folding_indices = get_folding_indices(problem)
    blocks = [begin
        rows = _operator_row_inds(block)
        all(i -> i in rows, iorbs) || throw(ArgumentError(
            "Reference density has incompatible orbital indices."
        ))
        extra_rows = filter(i -> !(i in iorbs), rows)
        length(extra_rows) == 1 || throw(ArgumentError(
            "Reference density must have one folding index per block."
        ))
        source_fold = only(extra_rows)
        # Equivalent problems generate different ITensor IDs for their local
        # fold indices. Require the canonical block tags and dimension before
        # mapping those IDs to the indices owned by this problem.
        dim(source_fold) == dim(fold) && tags(source_fold) == tags(fold) ||
            throw(ArgumentError("Reference density has an incompatible folding layout."))
        replaceinds(block, (source_fold, prime(source_fold)), (fold, prime(fold)))
    end for (block, fold) in zip(reference.tensors, folding_indices)]
    normalized = FullFoldedTensor(tensors=blocks)
    return _validate_reference_blocks(normalized, template)
end

# Raw Hartree/Fock kernels stay linear: ODA also applies them to density differences.
function _reference_self_energy(problem::HFProblem)
    problem.reference_density === nothing && return nothing
    return BandHartreeFock.memoize_field!(problem.cache, :reference_self_energy) do
        reference = problem.cache.prepared_reference
        workspace = interaction_workspace(problem)
        compute_hartree_tensor(problem, reference; workspace) -
            compute_fock_tensor(problem, reference; workspace)
    end
end

# Shared by iteration and band reconstruction; H0 always remains the original H0.
function _assemble_mean_field(problem::HFProblem, H0::AbstractFullTensor,
    hartree::AbstractFullTensor, fock::AbstractFullTensor)
    hamiltonian = H0 + hartree - fock
    reference_self_energy = _reference_self_energy(problem)
    return reference_self_energy === nothing ? hamiltonian : hamiltonian - reference_self_energy
end

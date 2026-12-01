const BHF = BandHartreeFock
const U = BandHartreeFock.Utils
const HF = BandHartreeFock.HartreeFock

# Construct small uniform, periodic folded, or ragged folded problems with complex orbitals.
function test_problem(
    kind::Symbol = :uniform;
    hartree::BHF.HartreeTreatment = FullHartree(), nonradial::Bool = false,
    multi::Bool = true
)
    domain = kind == :ragged ? ContinuumDomain{2}() :
        LatticeBZ((SVector(2π, 0.0), SVector(0.0, 2π)))
    grid = kind == :ragged ? construct_triangular_grid(domain, 2, 0.5) :
        construct_parallelogram_grid(domain, kind == :threefold ? (6, 3) : (4, 4))
    orbitals = multi ? (spin = Index(2, "spin"), valley = Index(2, "valley")) :
        (orb = Index(2, "orb"),)
    settings = ProblemSettings(iorbs = orbitals, momentum_grid = grid, params = nothing)
    irows = Tuple(values(orbitals))
    row_dims = map(dim, irows)
    block_size = prod(row_dims)
    blocks = [begin
        random_matrix = randn(ComplexF64, block_size, block_size)
        matrix = (random_matrix + random_matrix')/6 +
            Diagonal(collect(1:block_size)./block_size .+ 0.1norm(momentum)^2)
        ITensor(reshape(matrix, row_dims..., row_dims...), irows..., prime.(irows)...)
    end for (_, momentum) in get_momentum_gridpoints(grid)]
    H0 = grid isa BHF.TriangularGrid ? FullTensor{1}(blocks) : FullTensor{2}(blocks)
    interaction = nonradial ? construct_momentum_conserving_interaction(
        momentum -> 0.7 + 0.1cos(momentum[1]) + 0.2cos(momentum[2]), settings
    ) : construct_central_interaction(momentum -> 0.2/sqrt(0.3 + momentum^2), settings)
    momentum_structure = if kind == :uniform
        UniformMomentum()
    elseif kind == :threefold
        FoldedMomentum(Qs = (SVector{2, Float64}(2π/3, 0),), truncation_limit = 1)
    elseif kind == :fourfold
        FoldedMomentum(Qs = (SVector(π, 0.0), SVector(0.0, π)), truncation_limit = 1)
    else
        FoldedMomentum(Qs = (SVector(0.5, 0.0),), truncation_limit = 2)
    end
    return HFProblem(
        hamiltonian = H0, interaction = interaction, hartree_treatment = hartree,
        momentum_structure = momentum_structure, settings = settings
    )
end

# Obtain the bare Hamiltonian in the representation used by the solver.
bare_hamiltonian(problem::HFProblem) = problem.momentum_structure isa UniformMomentum ?
    problem.hamiltonian : fold_full_tensor(problem, problem.hamiltonian)

# Generate Hermitian densities with deliberately reversed tensor storage indices.
function random_density(problem::HFProblem; physical::Bool = true)
    H0 = bare_hamiltonian(problem)
    blocks = [begin
        irows = U._operator_row_inds(block)
        row_dims = map(dim, irows)
        block_size = prod(row_dims)
        random_matrix = randn(ComplexF64, block_size, block_size)
        matrix = (random_matrix + random_matrix')/2
        if physical
            matrix -= tr(matrix)/block_size * I
            matrix = 0.5I + 0.15matrix/max(opnorm(matrix), 1.0)
        end
        tensor = ITensor(reshape(Matrix(matrix), row_dims..., row_dims...), irows..., prime.(irows)...)
        storage_indices = reverse(Tuple(inds(tensor)))
        ITensor(Array(tensor, storage_indices...), storage_indices...)
    end for block in H0.tensors]
    return typeof(H0)(tensors = blocks)
end

# Construct a momentum-diagonal density before folding, useful for initialization checks.
function half_filled_density(template::BHF.AbstractFullTensor)
    blocks = [begin
        irows = U._operator_row_inds(block)
        row_dims = map(dim, irows)
        block_size = prod(row_dims)
        matrix = Matrix(0.5I, block_size, block_size)
        ITensor(reshape(matrix, row_dims..., row_dims...), irows..., prime.(irows)...)
    end for block in template.tensors]
    return typeof(template)(tensors = blocks)
end

# Resolve interaction conservation directly from momentum vectors, independently of cached geometry.
function reference_interactions(problem::HFProblem, ρ::BHF.AbstractFullTensor; orbital_values=nothing)
    orbitals = Tuple(values(problem.settings.iorbs))
    orbital_dims = map(dim, orbitals)
    orbital_size = prod(orbital_dims)
    points = collect(get_momentum_gridpoints(problem.settings.momentum_grid))
    num_momenta = length(points)
    grid = problem.settings.momentum_grid
    cell_volume = grid isa BHF.TriangularGrid ? sqrt(3)/2 * grid.k_spacing^2 : abs(det(hcat(grid.grid_basis...)))
    weight = cell_volume / (grid.domain isa LatticeBZ ? abs(det(hcat(grid.domain.reciprocal_basis...))) : (2pi)^length(first(points)[2]))
    interaction = problem.interaction.values
    value(k,kp,a,b) = orbital_values === nothing ? interaction[k,kp] : orbital_values[k,kp,a,b]
    hartree_blocks, fock_blocks = ITensor[], ITensor[]

    if ρ isa FullTensor
        matrices = [reshape(Array(block, orbitals..., prime.(orbitals)...), orbital_size, orbital_size)
            for block in ρ.tensors]
        charge = sum(diag, matrices)*weight
        for momentum_idx in 1:num_momenta
            fock = zeros(ComplexF64, orbital_size, orbital_size)
            for source_idx in 1:num_momenta, col in 1:orbital_size, row in 1:orbital_size
                fock[row,col] += weight * value(momentum_idx, source_idx,row,col) * matrices[source_idx][row,col]
            end
            hartree = zeros(ComplexF64,orbital_size,orbital_size)
            if problem.hartree_treatment isa FullHartree
                for row in 1:orbital_size, source in 1:orbital_size
                    hartree[row,row] += value(momentum_idx,momentum_idx,row,source)*charge[source]
                end
            end
            push!(hartree_blocks, ITensor(reshape(hartree, orbital_dims..., orbital_dims...), orbitals..., prime.(orbitals)...))
            push!(fock_blocks, ITensor(reshape(fock, orbital_dims..., orbital_dims...), orbitals..., prime.(orbitals)...))
        end
        return typeof(ρ)(tensors = hartree_blocks), typeof(ρ)(tensors = fock_blocks)
    end

    folding_indices = get_folding_indices(problem)
    _, unfold = get_folding_maps(problem)
    linear_indices = Dict(momentum_idx => idx for (idx, (momentum_idx, _)) in enumerate(points))
    physical_indices = [[linear_indices[unfold[(block_idx, fold_idx)]] for fold_idx in 1:dim(fold)]
        for (block_idx, fold) in enumerate(folding_indices)]
    arrays = [reshape(Array(block, fold, fold', orbitals..., prime.(orbitals)...), dim(fold), dim(fold), orbital_size, orbital_size)
        for (block, fold) in zip(ρ.tensors, folding_indices)]
    for (block_idx, fold) in enumerate(folding_indices)
        fold_size = dim(fold)
        fock = zeros(ComplexF64, fold_size, fold_size, orbital_size, orbital_size)
        hartree = zeros(ComplexF64, fold_size, fold_size, orbital_size, orbital_size)
        for output_row in 1:fold_size, output_col in 1:fold_size
            row_momentum = physical_indices[block_idx][output_row]
            col_momentum = physical_indices[block_idx][output_col]
            density_sum = zeros(ComplexF64,orbital_size)
            for (source_idx, source_fold) in enumerate(folding_indices), source_col in 1:dim(source_fold), source_row in 1:dim(source_fold)
                source_col_momentum = physical_indices[source_idx][source_col]
                source_row_momentum = physical_indices[source_idx][source_row]
                transfer = points[row_momentum][2] + points[source_col_momentum][2] -
                    points[col_momentum][2] - points[source_row_momentum][2]
                norm(wrap_to_BZ(transfer, problem.settings.momentum_grid.domain)) < 1e-10 || continue
                for col in 1:orbital_size, row in 1:orbital_size
                    fock[output_row, output_col,row,col] += weight * value(row_momentum,source_row_momentum,row,col) * arrays[source_idx][source_row,source_col,row,col]
                end
                for orb in 1:orbital_size
                    density_sum[orb] += arrays[source_idx][source_row,source_col,orb,orb]
                end
            end
            include_hartree = problem.hartree_treatment isa FullHartree ||
                (problem.hartree_treatment isa NeutralizingBackground && output_row != output_col)
            if include_hartree
                for orbital_idx in 1:orbital_size, source in 1:orbital_size
                    hartree[output_row, output_col, orbital_idx, orbital_idx] += value(row_momentum,col_momentum,orbital_idx,source)*density_sum[source]*weight
                end
            end
        end
        push!(hartree_blocks, ITensor(reshape(hartree, fold_size, fold_size, orbital_dims..., orbital_dims...), fold, fold', orbitals..., prime.(orbitals)...))
        push!(fock_blocks, ITensor(reshape(fock, fold_size, fold_size, orbital_dims..., orbital_dims...), fold, fold', orbitals..., prime.(orbitals)...))
    end
    return FullFoldedTensor(tensors = hartree_blocks), FullFoldedTensor(tensors = fock_blocks)
end

# Dense views for independent checks, without solver workspaces or packing plans.
operator_rows(block) = Tuple(i for i in inds(block) if plev(i) == 0)
function operator_matrix(block, rows=operator_rows(block))
    dims = map(dim, rows)
    return reshape(Array(block, rows..., prime.(rows)...), prod(dims), prod(dims))
end

density_trace(rho) = real(sum(block -> tr(operator_matrix(block)), rho.tensors))

function copy_problem(base; hamiltonian=base.hamiltonian, interaction=base.interaction,
    hartree=base.hartree_treatment, reference_density=nothing)
    return HFProblem(; hamiltonian, interaction, settings=base.settings,
        hartree_treatment=hartree, momentum_structure=base.momentum_structure, reference_density)
end

function test_method(solver, seed; kwargs...)
    solver == :SCF && return NaiveSCF(; ρ0=seed, mix_frac=0.6, kwargs...)
    solver == :ODA && return ODAMethod(; ρ0=seed, kwargs...)
    return DIISMethod(; preload_history=fill(seed, 3), history_length=3, kwargs...)
end

# Independently contract the interaction, then form the thermal fixed-point target.
function thermal_target(problem, rho; filling_frac=nothing, μ=nothing, temperature)
    delta = problem.reference_density === nothing ? rho :
        rho-(rho isa FullTensor ? problem.reference_density :
            fold_full_tensor(problem, problem.reference_density))
    hartree, fock = reference_interactions(problem, delta)
    hamiltonian = bare_hamiltonian(problem)+hartree-fock
    energies, states = hamiltonian isa FullTensor ?
        diagonalize_hamiltonian(problem, hamiltonian) :
        diagonalize_folded_hamiltonian(problem, hamiltonian)
    chemical_potential = filling_frac === nothing ? μ :
        find_μ(energies, filling_frac*sum(length, energies); T=temperature)
    occupations = [n_F.(e, chemical_potential, temperature) for e in energies]
    return construct_density_matrix_tensor(problem, states, occupations)
end

density_is_physical(rho) = all(rho.tensors) do block
    matrix = operator_matrix(block)
    ishermitian(matrix) && all(n -> -1e-10 <= n <= 1+1e-10, eigvals(Hermitian(matrix)))
end

# QWZ checks complex eigenvectors and a known integer invariant.
function chern_problem(; mass=-1.0, coupling=0.0, dims=(9, 9))
    grid = construct_parallelogram_grid(
        LatticeBZ((SVector(2pi, 0.0), SVector(0.0, 2pi))), dims)
    orb = Index(2, "orb")
    settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
    hamiltonian = build_full_tensor(settings) do k, _
        dz = mass+cos(k[1])+cos(k[2])
        ITensor(ComplexF64[dz sin(k[1])-im*sin(k[2]); sin(k[1])+im*sin(k[2]) -dz], orb, orb')
    end
    interaction = coupling == 0 ? NoInteraction() : construct_central_interaction(
        (q, a, b) -> a.orb == b.orb ? 0.0 : coupling, settings; orbital_indices=(:orb,))
    return HFProblem(; hamiltonian, interaction, settings,
        hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
end

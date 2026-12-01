using BandHartreeFock.OrderParameters

@testset "Tensor builders and original-grid accessors" begin
    for kind in (:uniform, :ragged)
        problem = test_problem(kind; multi=false)
        grid = problem.settings.momentum_grid
        orbital = only(values(problem.settings.iorbs))
        block(k, ik) = ITensor(ComplexF64[k[1] 0.2im; -0.2im k[2]], orbital, orbital')
        tuple_block(pair) = block(pair...)
        built = build_full_tensor(grid) do (k, ik)
            block(k, ik)
        end
        variants = (built, build_full_tensor(block, grid), build_full_tensor(grid, block),
            build_full_tensor(tuple_block, problem.settings),
            build_full_tensor(block, problem.settings), build_full_tensor(problem.settings, block))
        for tensor in variants
            @test typeof(tensor) == typeof(problem.hamiltonian)
            @test length(tensor.tensors) == get_num_gridpoints(grid)
            for (tensor_block, (ik, k)) in zip(tensor.tensors, get_momentum_gridpoints(grid))
                @test norm(tensor_block - block(k, ik)) == 0
            end
        end
        @test_throws ErrorException build_full_tensor((k, ik) -> error("callback failed"), grid)

        for (index, (ik, _)) in enumerate(get_momentum_gridpoints(grid))
            energies = get_noninteracting_spectrum_at_k(problem, ik)
            state = get_noninteracting_state_at_k(problem, ik)
            band = uniqueind(state, orbital)
            vectors = Array(state, orbital, band)
            matrix = U._operator_matrix(problem.hamiltonian.tensors[index], (orbital,))
            @test energies ≈ eigvals(Hermitian(matrix))
            @test vectors' * vectors ≈ I
            @test vectors * Diagonal(energies) * vectors' ≈ matrix
            @test get_noninteracting_spectrum_at_k(problem, ik) === energies
            @test get_noninteracting_state_at_k(problem, ik) === state
        end
        invalid_index = ntuple(_ -> 0, kind == :uniform ? 2 : 1)
        @test_throws BoundsError get_noninteracting_spectrum_at_k(problem, invalid_index)
        @test_throws BoundsError get_noninteracting_state_at_k(problem, invalid_index)
    end
end

@testset "NoInteraction state retrieval and preloading" begin
    for kind in (:uniform, :fourfold, :ragged), fixed_mu in (false, true)
        base = test_problem(kind; multi=false)
        problem = HFProblem(hamiltonian=base.hamiltonian, settings=base.settings,
            interaction=NoInteraction(), hartree_treatment=NoHartree(),
            momentum_structure=base.momentum_structure)
        options = fixed_mu ? (; μ=0.7) : (; filling_frac=0.5)
        expected = get_noninteracting_state(problem; filling_frac=fixed_mu ? nothing : 0.5,
            μ0=fixed_mu ? 0.7 : nothing, temperature=0.12)
        methods = (NaiveSCF(; options..., temperature=0.12, max_iter=2),
            ODAMethod(; options..., temperature=0.12, max_iter=2),
            DIISMethod(; options..., temperature=0.12, max_iter=2,
                history_length=1, preload_history=[expected]))
        for (i, method) in enumerate(methods)
            solver = SolverSettings(method=method, key=Symbol("no_interaction_", i))
            state = get_interacting_state(problem, solver)
            @test norm(state - expected) < 1e-10
            @test get_interacting_result(problem, solver; logging=false).converged
            @test get_interacting_state(problem, solver) === state
            @test get_interacting_state(problem,
                SolverSettings(method=FetchPreload(), key=solver.key)) === state
            remove_interacting_cache_entry!(problem, solver.key)
            @test !haskey(problem.cache.interacting_result, solver.key)
        end
        solver = SolverSettings(method=NaiveSCF(; options..., temperature=0.12), key=:bands)
        energies, states = get_interacting_bands(problem, solver)
        reference = kind == :uniform ? diagonalize_hamiltonian(problem, problem.hamiltonian) :
            diagonalize_folded_hamiltonian(problem, fold_full_tensor(problem, problem.hamiltonian))
        @test all(isapprox.(energies, reference[1]))
        @test length(states) == length(bare_hamiltonian(problem).tensors)
        @test get_interacting_bands(problem, solver) === problem.cache.interacting_bands[:bands]
        @test_throws ArgumentError get_interacting_state(problem,
            SolverSettings(method=NaiveSCF(filling_frac=0.5, μ=0.0), key=:invalid))
    end
end

@testset "HDF5 density round trips with fresh problem indices" begin
    for kind in (:uniform, :fourfold, :ragged)
        source = test_problem(kind)
        target = test_problem(kind)
        density = random_density(source)
        source_blocks = bare_hamiltonian(source).tensors
        target_blocks = bare_hamiltonian(target).tensors
        energies = [[1.0, 2.0], [3.0]]
        mktempdir() do directory
            filename = joinpath(directory, "solution.h5")
            @test U.save_solution(filename, density; energies) == filename
            U.h5open(filename, "r") do file
                raw = U.read_density_matrix(file, "rho")
                raw_blocks = raw isa Vector ? raw : raw.tensors
                @test all(norm(a-b) == 0 for (a, b) in zip(raw_blocks, density.tensors))
                @test read(file["energies"], "num_blocks") == 2
                @test read(file["energies/blocks"], "1") == energies[1]
                loaded = U.read_density_matrix(file, "rho", target)
                @test typeof(loaded) == typeof(density)
                @test length(loaded.tensors) == length(density.tensors)
                for (saved, restored, source_block, target_block) in
                    zip(density.tensors, loaded.tensors, source_blocks, target_blocks)
                    @test issetequal(inds(restored), inds(target_block))
                    @test U._operator_matrix(saved, U._operator_row_inds(source_block)) ≈
                        U._operator_matrix(restored, U._operator_row_inds(target_block))
                end
                preload_result(target, :loaded; ρ_final=loaded)
                @test get_interacting_state(target,
                    SolverSettings(method=FetchPreload(), key=:loaded)) === loaded
            end
        end
    end
end

@testset "Block-based rotation projections and order parameters" begin
    grid = construct_triangular_grid(ContinuumDomain{2}(), 2, 0.4; offset_angle=0.37)
    orbital = Index(2, "rotation orbital")
    settings = ProblemSettings(iorbs=(orbital=orbital,), momentum_grid=grid, params=nothing)
    hamiltonian = build_full_tensor(grid) do k, ik
        ITensor(ComplexF64[k[1] 0.1im; -0.1im -k[1]], orbital, orbital')
    end
    problem = HFProblem(; hamiltonian, settings, interaction=NoInteraction(),
        hartree_treatment=NoHartree(), momentum_structure=UniformMomentum())
    density = random_density(problem)
    snapshot = deepcopy(density)
    points = grid.grid_k_points
    rows = (orbital,)
    matrices = [U._operator_matrix(block, rows) for block in density.tensors]
    for (order, make_rotation, make_projection) in
        ((3, create_C3_grid_rotation, create_C3_projection),
         (6, create_C6_grid_rotation, create_C6_projection))
        angle = 2pi / order
        rotation_matrix = [cos(angle) -sin(angle); sin(angle) cos(angle)]
        destinations = [argmin(norm.(points .- Ref(rotation_matrix * point))) for point in points]
        rotate = make_rotation(problem)
        rotated = rotate(density)
        for i in eachindex(points)
            @test points[destinations[i]] ≈ rotation_matrix * points[i] atol=1e-12
            @test norm(rotated.tensors[destinations[i]] - density.tensors[i]) == 0
            @test rotated.tensors[destinations[i]] !== density.tensors[i]
        end
        cycled = density
        for _ in 1:order
            cycled = rotate(cycled)
        end
        @test norm(cycled - density) < 1e-12
        @test_throws DimensionMismatch rotate(FullTensor{1}(density.tensors[1:end-1]))

        # A complex spin rotation closes up to -I, and exposes conjugation errors.
        orbital_matrix = Matrix(Diagonal(ComplexF64[cis(pi/order), cis(-pi/order)]))
        operator = ITensor(orbital_matrix, orbital, orbital')
        project = make_projection(problem, operator)
        projected = project(density)
        @test norm(project(projected) - projected) < 1e-12
        @test sum(block -> tr(U._operator_matrix(block, rows)), projected.tensors) ≈ sum(tr, matrices)
        for i in eachindex(points)
            target = U._operator_matrix(projected.tensors[destinations[i]], rows)
            original = U._operator_matrix(projected.tensors[i], rows)
            @test target ≈ orbital_matrix * original * orbital_matrix'
        end
        symmetry = construct_symmetry_order_parameter(rotate, operator, :rotation)
        @test symmetry(problem, projected) < 1e-12
        @test symmetry(problem, density) > 1e-4
        @test_throws ArgumentError make_projection(problem, 2operator)
        nonclosing = ITensor(Matrix(Diagonal(ComplexF64[1, cis(0.2)])), orbital, orbital')
        @test_throws ArgumentError make_projection(problem, nonclosing)
    end
    @test norm(density - snapshot) == 0
    pauli_y = ComplexF64[0 -im; im 0]
    operator = ITensor(pauli_y, orbital, orbital')
    op = construct_scalar_order_parameter(settings, operator; key=:y)
    @test op(problem, density) ≈ sum(matrix -> tr(matrix * pauli_y), matrices)
    @test construct_scalar_order_parameter(operator)(problem, density) ≈ op(problem, density)
    other = Index(2, "wrong orbital")
    @test_throws ArgumentError construct_scalar_order_parameter(settings, ITensor(pauli_y, other, other'))
    result = naive_SCF(problem, NaiveSCF(filling_frac=0.5, max_iter=0);
        store_order_params=OrderParameterList([op]), logging=false)
    @test result.order_param_trace[1, 1] ≈ op(problem, result.ρ_final)
end

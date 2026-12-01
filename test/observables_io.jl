@testset "Order parameters, symmetry, and persistence" begin
    @testset "Folded charge-density-wave workflow" begin
        grid = construct_parallelogram_grid(LatticeBZ((SVector(2pi),)), (10,))
        orb = Index(1, "orb")
        settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
        hamiltonian = build_full_tensor(settings) do k, _
            ITensor(reshape([-2cos(k[1])], 1, 1), orb, orb')
        end
        interaction = construct_central_interaction(q -> 6cos(q), settings)
        problem = HFProblem(; hamiltonian, interaction, settings, hartree_treatment=FullHartree(),
            momentum_structure=FoldedMomentum(Qs=(SVector{1,Float64}(pi),), truncation_limit=1))
        seed = construct_folded_ρ0(problem; occupation=0.5, coherence=0.01)
        order = FoldedOperatorOrderParameter(m_row=(0,), m_col=(1,),
            orbital_operator=onehot(orb=>1)*onehot(orb'=>1), key=:cdw)
        solver = SolverSettings(key=:cdw, method=ODAMethod(ρ0=seed,
            filling_frac=0.5, temperature=0.02, max_iter=150, termwise_tol=1e-8))
        result = get_interacting_result(problem, solver; logging=false)
        @test result.converged
        @test abs(order(problem, result.ρ_final)) > 0.2
        bands, _ = get_interacting_bands(problem, solver)
        @test minimum(e -> e[2], bands)-maximum(e -> e[1], bands) > 2.0
        control = HFProblem(; hamiltonian, interaction, settings,
            hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
        uniform = get_interacting_result(control, SolverSettings(method=ODAMethod(
            filling_frac=0.5, temperature=0.02, max_iter=150)); logging=false)
        @test uniform.converged
        @test compute_free_energy(problem, result; temperature=0.02) <
            compute_free_energy(control, uniform; temperature=0.02)-1e-3
    end

    problem = test_problem(:uniform; multi=false)
    orb = problem.settings.iorbs.orb
    rho = random_density(problem)
    sigma_y = ComplexF64[0 -im; im 0]
    operator = construct_scalar_order_parameter(problem.settings,
        ITensor(sigma_y, orb, orb'); key=:orbital_y)
    expected = sum(block -> tr(Array(block, orb, orb')*sigma_y), rho.tensors)
    @test operator(problem, rho) ≈ expected
    result = get_interacting_result(problem, SolverSettings(key=:trace,
        method=ODAMethod(ρ0=rho, filling_frac=0.5, temperature=0.12,
            max_iter=2, termwise_tol=-1)); store_ρs=true,
        store_order_params=OrderParameterList([operator]), logging=false)
    @test find_op_trace(result, :orbital_y) ≈ [operator(problem, state) for state in result.ρ_trace]
    @test find_op_trace(result, :absent) === nothing

    triangular = test_problem(:ragged; multi=false)
    uniform = HFProblem(; hamiltonian=triangular.hamiltonian, interaction=NoInteraction(),
        settings=triangular.settings, hartree_treatment=NoHartree(), momentum_structure=UniformMomentum())
    density = random_density(uniform)
    spin = uniform.settings.iorbs.orb
    project = create_C3_projection(uniform, ITensor(Matrix{Float64}(I, 2, 2), spin, spin'))
    projected = project(density)
    @test norm(project(projected)-projected) < 1e-12
    @test density_trace(projected) ≈ density_trace(density)

    # Reload into fresh ITensor indices, as required when resuming a calculation.
    for kind in (:uniform, :ragged)
        source = test_problem(kind; multi=false)
        target = test_problem(kind; multi=false)
        density = random_density(source)
        mktempdir() do directory
            path = joinpath(directory, "solution.h5")
            U.save_solution(path, density)
            restored = U.h5open(path, "r") do file
                U.read_density_matrix(file, "rho", target)
            end
            @test typeof(restored) == typeof(density)
            @test all(zip(density.tensors, restored.tensors, bare_hamiltonian(source).tensors,
                bare_hamiltonian(target).tensors)) do (saved, loaded, source_block, target_block)
                isapprox(operator_matrix(saved, operator_rows(source_block)),
                    operator_matrix(loaded, operator_rows(target_block)); atol=1e-12)
            end
            @test all(zip(restored.tensors, bare_hamiltonian(target).tensors)) do (loaded, h0)
                issetequal(inds(loaded), inds(h0))
            end
            preload_result(target, :loaded; ρ_final=restored)
            @test get_interacting_state(target, SolverSettings(key=:loaded, method=FetchPreload())) === restored
        end
    end
end

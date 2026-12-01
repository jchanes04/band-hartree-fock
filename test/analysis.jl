@testset "Energy and topology analysis" begin
    @testset "Analytic energies, entropy, and integration weights" begin
        for (continuum, count) in ((false, 3), (false, 5), (true, 3), (true, 5))
            grid = continuum ? construct_parallelogram_grid(ContinuumDomain{1}(), (count,);
                grid_basis=(SVector(0.5),)) :
                construct_parallelogram_grid(LatticeBZ((SVector(2pi),)), (count,))
            orb = Index(2, "orb")
            settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
            hamiltonian = build_full_tensor(settings) do k, _
                ITensor(Matrix(Diagonal([-1.0, 2.0])), orb, orb')
            end
            problem = HFProblem(; hamiltonian, settings,
                interaction=construct_central_interaction(q -> 0.3, settings),
                hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())
            rho = build_full_tensor(settings) do k, _
                ITensor(Matrix(Diagonal([0.2, 0.7])), orb, orb')
            end
            volume = continuum ? count*0.5/(2pi) : 1.0
            expected_energy = volume*(-0.2+2*0.7)+volume^2*0.3*0.2*0.7
            entropy_term = volume*sum(n*log(n)+(1-n)*log1p(-n) for n in (0.2, 0.7))
            @test compute_energy(problem, rho) ≈ expected_energy
            @test compute_free_energy(problem, rho; temperature=0.17) ≈ expected_energy+0.17entropy_term
            result = preload_result(problem, :energy; ρ_final=rho)
            solver = SolverSettings(key=:energy, method=FetchPreload())
            @test compute_energy(problem, result) == compute_energy(problem, solver)
            @test compute_free_energy(problem, solver; temperature=0.17) ≈ expected_energy+0.17entropy_term
            if !continuum && count == 3
                @test_throws ArgumentError compute_free_energy(problem, rho; temperature=-0.1)
                projector = filled_band_reference(problem.hamiltonian, settings; noccupied=1)
                @test compute_free_energy(problem, projector; temperature=0.17) ≈ compute_energy(problem, projector)
            end
        end
        # Energy accepts original-grid densities for folded problems.
        problem = test_problem(:fourfold; multi=false)
        rho = half_filled_density(problem.hamiltonian)
        @test compute_energy(problem, rho) ≈ compute_energy(problem, fold_full_tensor(problem, rho))
    end

    @testset "Chern phases, flux normalization, and gauge invariance" begin
        for (mass, expected) in ((-3.0, 0), (-1.0, -1), (1.0, 1))
            problem = chern_problem(; mass)
            chern, matrix = compute_chern_number(problem, FixedBandSelection([1]))
            field = compute_berry_curvature(problem)
            @test chern ≈ expected atol=1e-10
            @test sum(field.values) ≈ chern atol=1e-12
            @test matrix ≈ permutedims(field.matrix)
            @test abs(first(compute_chern_number(problem, FixedBandSelection([1, 2])))) < 1e-12
            _, states = get_noninteracting_bands(problem)
            states .= [cis(0.37i)*state for (i, state) in enumerate(states)]
            @test compute_berry_curvature(problem).values ≈ field.values atol=1e-12
        end
        problem = chern_problem()
        @test_throws ArgumentError compute_chern_number(problem, FixedBandSelection([1, 1]))
        @test_throws ArgumentError compute_berry_curvature(problem; band_selection=FixedBandSelection([3]))
        # Singular overlaps propagate undefined flux, rather than a spurious zero.
        _, states = get_noninteracting_bands(problem)
        orb = problem.settings.iorbs.orb
        band = uniqueind(states[1], orb)
        states[1] = ITensor(ComplexF64[1 0; 0 1], orb, band)
        states[2] = ITensor(ComplexF64[0 1; 1 0], orb, band)
        @test isnan(first(compute_chern_number(problem)))
    end

    @testset "Interacting topology uses the converged HF bands" begin
        problem = chern_problem(; coupling=3.0)
        solver = SolverSettings(key=:chern, method=ODAMethod(
            filling_frac=0.5, temperature=0.02, max_iter=150, termwise_tol=1e-8))
        result = get_interacting_result(problem, solver; logging=false)
        @test result.converged
        @test first(compute_chern_number(problem)) ≈ -1 atol=1e-10
        @test abs(first(compute_chern_number(problem, solver))) < 1e-10
        @test abs(sum(compute_berry_curvature(problem, solver).values)) < 1e-10
    end
end


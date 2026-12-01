@testset "Self-consistent solvers" begin
    @testset "Convergence, ensembles, and cached results" begin
        for solver in (:SCF, :ODA, :DIIS), kind in (:uniform, :ragged)
            @testset "$solver $kind" begin
                problem = test_problem(kind; multi=false)
                temperature = 0.12
                options = kind == :uniform ? (; filling_frac=0.5) : (; μ=0.7)
                seed = kind == :uniform ? get_noninteracting_state(problem; filling_frac=0.5, temperature) :
                    get_noninteracting_state(problem; μ0=0.7, temperature)
                snapshot = deepcopy(seed)
                settings = SolverSettings(key=:solution, method=test_method(solver, seed;
                    options..., temperature, max_iter=150, termwise_tol=1e-8))
                result = get_interacting_result(problem, settings; store_ρs=true, logging=false)
                @test result.converged
                target = thermal_target(problem, result.ρ_final; options..., temperature)
                entries = sum(block -> prod(dim, inds(block)), result.ρ_final.tensors)
                @test norm(target-result.ρ_final)/sqrt(entries) <= 2e-8
                @test all(density_is_physical, result.ρ_trace)
                @test norm(seed-snapshot) == 0
                if kind == :uniform
                    count = get_num_gridpoints(problem.settings.momentum_grid)
                    @test all(rho -> isapprox(density_trace(rho), count; atol=1e-8), result.ρ_trace)
                end
                if solver == :ODA
                    values = [compute_free_energy(problem, rho; temperature)-
                        (kind == :ragged ? 0.7get_momentum_weight(problem.settings.momentum_grid)*density_trace(rho) : 0)
                        for rho in result.ρ_trace]
                    @test all(diff(values) .<= 1e-9)
                end
                @test get_interacting_result(problem, settings; logging=false) === result
                @test get_interacting_state(problem, settings) === result.ρ_final
                bands = get_interacting_bands(problem, settings)
                @test get_interacting_bands(problem, settings) === bands
                remove_interacting_cache_entry!(problem, :solution)
                @test_throws ErrorException get_interacting_result(problem,
                    SolverSettings(key=:solution, method=FetchPreload()); logging=false)
            end
        end
    end

    @testset "Thermal residuals include changing occupations" begin
        base = test_problem(:uniform; multi=false)
        orb = base.settings.iorbs.orb
        hamiltonian = build_full_tensor(base.settings) do k, _
            ITensor(Matrix(Diagonal([-0.01, 0.01])), orb, orb')
        end
        problem = copy_problem(base; hamiltonian, hartree=NoHartree(),
            interaction=construct_central_interaction(q -> 0.18, base.settings))
        seed = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.05)
        @test norm(thermal_target(problem, seed; filling_frac=0.5, temperature=0.05)-seed) > 1e-3
        settings = SolverSettings(key=:thermal, method=test_method(:DIIS, seed;
            filling_frac=0.5, temperature=0.05, max_iter=50, termwise_tol=1e-9))
        result = get_interacting_result(problem, settings; logging=false)
        @test result.converged
        @test norm(thermal_target(problem, result.ρ_final; filling_frac=0.5,
            temperature=0.05)-result.ρ_final) < 1e-7
        # Tiny SCF mixing must not disguise an unconverged fixed-point residual.
        short = get_interacting_result(problem, SolverSettings(key=:short,
            method=NaiveSCF(ρ0=seed, filling_frac=0.5, temperature=0.05,
                mix_frac=1e-10, max_iter=1, termwise_tol=1e-8)); logging=false)
        @test !short.converged
    end

    @testset "Initialization and essential input validation" begin
        problem = test_problem(:fourfold; multi=false)
        seed = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.12)
        for Method in (NaiveSCF, ODAMethod)
            result = get_interacting_result(problem, SolverSettings(key=Symbol(string(Method)),
                method=Method(filling_frac=0.5, temperature=0.12, max_iter=0)); logging=false)
            @test norm(result.ρ_final-seed) < 1e-12
            @test !result.converged
        end
        for solver in (:SCF, :ODA, :DIIS)
            @test_throws ArgumentError get_interacting_result(problem, SolverSettings(
                key=:invalid, method=test_method(solver, seed; filling_frac=0.5, μ=0.0)); logging=false)
            @test_throws ArgumentError get_interacting_result(problem, SolverSettings(
                key=:invalid, method=test_method(solver, 3seed; filling_frac=0.5)); logging=false)
        end
    end
end

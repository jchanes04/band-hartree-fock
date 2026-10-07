# Each case adds a distinct geometry, ensemble, projection, or temperature schedule.
const ITERATION_CASES = (
    (kind = :uniform, fixed_mu = false, projection = identity, temperature = 0.12),
    (kind = :threefold, fixed_mu = true, projection = identity, temperature = 0.12),
    (kind = :fourfold, fixed_mu = false, projection = diagonal_projection, temperature = 0.12),
    (kind = :ragged, fixed_mu = true, projection = inplace_diagonal_projection, temperature = iteration -> 0.2/iteration)
)

@testset "Solver trajectories and density ownership" begin
    for case in ITERATION_CASES
        problem = test_problem(case.kind)
        initial = [random_density(problem) for _ in 1:3]
        snapshots = deepcopy(initial)
        for solver in (:ODA, :DIIS, :SCF)
            @testset "$solver $(case.kind)" begin
                method = test_method(
                    solver, initial;
                    filling_frac = case.fixed_mu ? nothing : 0.5, μ = case.fixed_mu ? 1.0 : nothing,
                    temperature = case.temperature, projection = case.projection,
                    max_iter = 3, termwise_tol = -1
                )
                result = run_solver(problem, method; store_ρs = true)
                trajectory, errors = reference_iteration(
                    problem, initial, 3;
                    solver, fixed_mu = case.fixed_mu, projection = case.projection,
                    temperature = case.temperature
                )
                @test result.n_iter == 3 && !result.converged
                @test length(result.ρ_trace) == 4
                @test maximum(norm(actual - expected) for (actual, expected) in zip(result.ρ_trace, trajectory)) < 1e-7
                @test isapprox(result.errors, errors; atol = 1e-8)
                @test all(norm(ρ - snapshot) == 0 for (ρ, snapshot) in zip(initial, snapshots))
                @test all(isfinite(HF._density_entropy(ρ)) for ρ in result.ρ_trace)
                if !case.fixed_mu
                    @test all(isapprox(HF._density_trace(ρ), HF._density_trace(last(initial)); atol = 1e-8)
                        for ρ in result.ρ_trace)
                end
                if solver == :ODA && case.temperature isa Real && case.projection === identity
                    energies = [reference_energy(problem, ρ; temperature = case.temperature, μ = method.μ)
                        for ρ in result.ρ_trace]
                    @test all(diff(energies) .<= 1e-9)
                end
            end
        end
    end
end

@testset "Solver initialization, convergence, and sampling" begin
    for kind in (:uniform, :threefold, :ragged)
        problem = test_problem(kind)
        seed = get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.12)
        for solver in (:ODA, :DIIS, :SCF)
            @testset "$solver $kind" begin
                method = test_method(
                    solver, [seed, seed]; filling_frac = 0.5, temperature = 0.12,
                    max_iter = 100, termwise_tol = 1e-8
                )
                @test method.projection === identity
                solution = run_solver(problem, method)
                @test solution.converged
                target = reference_target(problem, solution.ρ_final)
                @test residual_rms(target - solution.ρ_final) <= 1e-8 + 1e-12

                # Explicit uniform seeds must be converted before folded iterations start.
                uniform_seed = half_filled_density(problem.hamiltonian)
                expected = kind == :uniform ? uniform_seed : fold_full_tensor(problem, uniform_seed)
                for limit in (0, 1)
                    short_method = test_method(
                        solver, [uniform_seed]; filling_frac = 0.5, max_iter = limit,
                        termwise_tol = -1
                    )
                    result = run_solver(problem, short_method; store_ρs = 1)
                    @test result.n_iter == limit && !result.converged
                    @test length(result.errors) == limit
                    @test length(result.ρ_trace) == 1
                    @test norm(first(result.ρ_trace) - expected) == 0
                    limit == 0 && @test norm(result.ρ_final - expected) == 0
                end

                calls = Int[]
                schedule = iteration -> (push!(calls, iteration); 0.2/iteration)
                scheduled = test_method(
                    solver, [seed]; filling_frac = 0.5, temperature = schedule,
                    max_iter = 3, termwise_tol = -1
                )
                result = run_solver(
                    problem, scheduled; store_ρs = true,
                    store_order_params = (HF.OrderParameterList([TestParticleCount()]), 2)
                )
                @test calls == [1, 2, 3]
                @test size(result.order_param_trace) == (1, 2)
                @test isapprox(vec(result.order_param_trace),
                    HF._density_trace.([first(result.ρ_trace), last(result.ρ_trace)]); atol = 1e-8)

                @test_throws ArgumentError run_solver(problem,
                    test_method(solver, [seed]; filling_frac = 0.5, projection = ρ -> 0.9ρ, max_iter = 1))
            end
        end
    end
end

@testset "Solver filling endpoints and invalid settings" begin
    problem = test_problem(:threefold)
    for solver in (:ODA, :DIIS, :SCF)
        @testset "$solver" begin
            for filling_frac in (0.0, 1.0)
                seed = get_noninteracting_state(problem; filling_frac, temperature = 0.12)
                result = run_solver(problem, test_method(
                    solver, [seed]; filling_frac, temperature = 0.12, max_iter = 3
                ))
                @test result.converged && result.n_iter == 1
                @test last(result.errors) <= 1e-9
            end
            seed = random_density(problem)
            for settings in (
                (; filling_frac = 1.1), (; filling_frac = 0.5, μ = 1.0),
                (; filling_frac = nothing), (; filling_frac = 0.5, temperature = 0.0),
                (; filling_frac = 0.5, max_iter = -1), (; filling_frac = 0.5, termwise_tol = NaN)
            )
                @test_throws ArgumentError run_solver(problem, test_method(solver, [seed]; settings...))
            end
            @test_throws ArgumentError run_solver(problem,
                test_method(solver, [0.1seed]; filling_frac = 0.5))
        end
    end
end

@testset "Noninteracting initialization without a supplied density" begin
    for kind in (:uniform, :ragged)
        problem = test_problem(kind)
        for Method in (ODAMethod, NaiveSCF)
            for fixed_mu in (false, true)
                method = Method(
                    filling_frac = fixed_mu ? nothing : 0.5, μ = fixed_mu ? 1.0 : nothing,
                    temperature = 0.12, max_iter = 0
                )
                result = run_solver(problem, method)
                expected = get_noninteracting_state(
                    problem; filling_frac = method.filling_frac, μ0 = method.μ, temperature = 0.12
                )
                @test norm(result.ρ_final - expected) < 1e-12
            end
        end
        # DIIS requires an explicit history rather than an omitted initial density.
        seed = random_density(problem)
        @test_throws ArgumentError run_solver(problem, DIISMethod(filling_frac = 0.5, preload_history = [seed]))
        @test_throws ArgumentError run_solver(problem, DIISMethod(filling_frac = 0.5, preload_history = [seed], history_length = 0))
    end
end

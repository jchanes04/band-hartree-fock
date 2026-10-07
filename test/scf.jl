@testset "SCF linear mixing and unmixed convergence residual" begin
    for kind in (:uniform, :threefold, :ragged)
        problem = test_problem(kind)
        initial = random_density(problem)
        target = reference_target(problem, initial)
        expected_error = residual_rms(target - initial)
        @test expected_error > 1e-6

        for mix_frac in (0.0, 0.3, 1.0)
            result = naive_SCF(
                problem, NaiveSCF(
                    filling_frac = 0.5, ρ0 = initial, temperature = 0.12,
                    mix_frac = mix_frac, max_iter = 1, termwise_tol = 1e-10
                ); logging = false
            )
            @test !result.converged && result.n_iter == 1
            @test isapprox(only(result.errors), expected_error; atol = 1e-12)
            @test norm(result.ρ_final - (initial + mix_frac * (target - initial))) < 1e-10
        end
    end
    problem = test_problem()
    for mix_frac in (-0.1, 1.1, NaN)
        @test_throws ArgumentError naive_SCF(problem,
            NaiveSCF(filling_frac = 0.5, mix_frac = mix_frac); logging = false)
    end
end

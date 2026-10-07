@testset "Quadratic ODA and physical energy derivatives" begin
    for a in (-3.0, -0.2, 0.0, 0.2, 3.0), b in (-4.0, -0.1, 0.0, 0.1, 4.0)
        lambda = HF._oda_fraction(a, b)
        @test 0 <= lambda <= 1
        @test a*lambda + b*lambda^2/2 <= minimum(a*fraction + b*fraction^2/2 for fraction in 0:0.001:1) + 1e-12
    end
    @test HF._oda_fraction(-0.5, 2.0) == 0.25 # The former inverted ratio is wrong here.
    @test HF._oda_fraction(1.0, 2.0) == 0.0
    @test_throws ArgumentError HF._oda_fraction(NaN, 1.0)
    for kind in (:uniform, :threefold, :ragged), hartree_treatment in (FullHartree(), NeutralizingBackground())
        problem = test_problem(kind; hartree = hartree_treatment)
        old_ρ, new_ρ = random_density(problem), random_density(problem)
        hartree, fock = reference_interactions(problem, old_ρ)
        Δρ = new_ρ - old_ρ
        dH, dF = reference_interactions(problem, Δρ)
        a = trace_product(Δρ, bare_hamiltonian(problem) + hartree - fock)
        b = trace_product(Δρ, dH - dF)
        initial_energy = reference_energy(problem, old_ρ)
        for fraction in (0.1, 0.4, 1.0)
            @test isapprox(reference_energy(problem, old_ρ + fraction * Δρ) - initial_energy,
                a*fraction + b*fraction^2/2; atol = 1e-9, rtol = 1e-9)
        end
        step = HF._oda_step(problem, old_ρ, new_ρ, bare_hamiltonian(problem) + hartree - fock)
        @test reference_energy(problem, step.rho) <= initial_energy + 1e-10
        @test norm(compute_fock_tensor(problem, step.rho) - (fock + step.lambda * step.dF)) < 1e-10
        @test norm(compute_hartree_tensor(problem, step.rho) - (hartree + step.lambda * step.dH)) < 1e-10
    end
end


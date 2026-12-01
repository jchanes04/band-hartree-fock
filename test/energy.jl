using BandHartreeFock.Analysis

# Constant two-orbital model with a known kinetic and contact-interaction energy.
function energy_test_problem(; continuum=false, count=4, hartree=FullHartree(), interacting=true)
    domain = continuum ? ContinuumDomain{1}() : LatticeBZ((SVector(2pi),))
    grid = continuum ? construct_parallelogram_grid(domain, (count,); grid_basis=(SVector(0.5),)) :
        construct_parallelogram_grid(domain, (count,))
    orb = Index(2, "energy orbital")
    settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
    h0 = FullTensor{1}([ITensor(Matrix(Diagonal([-1.0, 2.0])), orb, orb') for _ in 1:count])
    interaction = interacting ? construct_central_interaction(q -> 0.3, settings) : NoInteraction()
    problem = HFProblem(; hamiltonian=h0, interaction, hartree_treatment=hartree,
        momentum_structure=UniformMomentum(), settings)
    rho = FullTensor{1}([ITensor(Matrix(Diagonal([0.2, 0.7])), orb, orb') for _ in 1:count])
    return problem, rho
end

@testset "Analytic energies and physical normalization" begin
    temperature = 0.17
    negative_entropy = sum(n*log(n)+(1-n)*log1p(-n) for n in (0.2, 0.7))
    for continuum in (false, true), count in (4, 6),
        treatment in (FullHartree(), NoHartree(), NeutralizingBackground()), interacting in (false, true)
        problem, rho = energy_test_problem(; continuum, count, hartree=treatment, interacting)
        volume = continuum ? count*0.5/(2pi) : 1.0
        kinetic = volume*(-0.2+2*0.7)
        interaction = !interacting ? 0.0 : treatment isa FullHartree ?
            volume^2*0.3*0.2*0.7 : -volume^2*0.3*(0.2^2+0.7^2)/2
        expected = kinetic+interaction
        @test compute_energy(problem, rho) ≈ expected
        @test compute_free_energy(problem, rho; temperature=0) ≈ expected
        @test compute_free_energy(problem, rho; temperature) ≈
            expected+temperature*volume*negative_entropy
    end
end

@testset "Energy contractions, references, and folded densities" begin
    for kind in (:uniform, :fourfold, :ragged),
        treatment in (FullHartree(), NoHartree(), NeutralizingBackground()), use_reference in (false, true)
        base = test_problem(kind; hartree=treatment, multi=false)
        reference = use_reference ? 0.3half_filled_density(base.hamiltonian) : nothing
        problem = HFProblem(; hamiltonian=base.hamiltonian, interaction=base.interaction,
            hartree_treatment=treatment, momentum_structure=base.momentum_structure,
            settings=base.settings, reference_density=reference)
        rho = random_density(problem)
        snapshot = deepcopy(rho)
        weight = get_momentum_weight(problem.settings.momentum_grid)
        @test compute_energy(problem, rho) ≈ weight*reference_energy(problem, rho)
        @test compute_free_energy(problem, rho; temperature=0.13) ≈
            weight*reference_energy(problem, rho; temperature=0.13)
        @test norm(rho-snapshot) == 0

        if use_reference
            ref = problem.cache.prepared_reference
            @test compute_energy(problem, ref) == 0
            # The full reference density still carries entropy.
            @test compute_free_energy(problem, ref; temperature=0.13) < 0
        end
        if kind != :uniform
            original = half_filled_density(problem.hamiltonian)
            folded = fold_full_tensor(problem, original)
            @test compute_energy(problem, original) ≈ compute_energy(problem, folded)
            @test compute_free_energy(problem, original; temperature=0.13) ≈
                compute_free_energy(problem, folded; temperature=0.13)
        end
    end
end

@testset "Energy result and solver-settings inputs" begin
    for kind in (:uniform, :ragged)
        problem = test_problem(kind; multi=false)
        rho = random_density(problem)
        result = preload_result(problem, :energy_test; ρ_final=rho)
        settings = SolverSettings(method=FetchPreload(), key=:energy_test)
        expected = compute_energy(problem, rho)
        expected_free = compute_free_energy(problem, rho; temperature=0.2)
        @test compute_energy(problem, result) == expected
        @test compute_energy(problem, settings) == expected
        @test compute_free_energy(problem, result; temperature=0.2) == expected_free
        @test compute_free_energy(problem, settings; temperature=0.2) == expected_free
        @test get_interacting_result(problem, settings) === result
        @test result.energies === nothing
    end
    # A cached result can also be an unconverged solver state.
    problem, rho = energy_test_problem()
    settings = SolverSettings(method=NaiveSCF(ρ0=rho, μ=0.0, temperature=0.12, max_iter=0), key=:energy_trial)
    result = get_interacting_result(problem, settings; logging=false)
    @test !result.converged
    @test compute_energy(problem, settings) ≈ compute_energy(problem, result.ρ_final)
end

@testset "Energy input validation and entropy endpoints" begin
    problem, rho = energy_test_problem()
    @test_throws DimensionMismatch compute_energy(problem, FullTensor{1}(rho.tensors[1:end-1]))
    @test_throws ArgumentError compute_energy(problem, FullFoldedTensor(rho.tensors))
    _, other_rho = energy_test_problem()
    @test_throws ArgumentError compute_energy(problem, other_rho)
    orb = problem.settings.iorbs.orb
    for matrix in ([0.2 0.1; 0.0 0.7], [NaN 0.0; 0.0 0.7])
        invalid = deepcopy(rho)
        invalid.tensors[1] = ITensor(matrix, orb, orb')
        @test_throws ArgumentError compute_energy(problem, invalid)
    end
    for temperature in (-1.0, Inf, NaN)
        @test_throws ArgumentError compute_free_energy(problem, rho; temperature)
    end
    for occupations in ([0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
        projector = FullTensor{1}([ITensor(Matrix(Diagonal(occupations)), orb, orb') for _ in rho.tensors])
        @test compute_free_energy(problem, projector; temperature=0.3) == compute_energy(problem, projector)
    end
    @test_throws ArgumentError compute_free_energy(problem, 3rho; temperature=0.1)
end

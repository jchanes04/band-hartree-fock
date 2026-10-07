@testset "DIIS packing, overlaps, and history updates" begin
    for kind in (:uniform, :threefold, :fourfold, :ragged)
        problem = test_problem(kind; nonradial = true)
        densities = [random_density(problem) for _ in 1:3]
        hamiltonians = [begin
            hartree, fock = reference_interactions(problem, ρ)
            bare_hamiltonian(problem) + hartree - fock
        end for ρ in densities]
        residuals = [HF._diis_residual(hamiltonian, ρ) for (hamiltonian, ρ) in zip(hamiltonians, densities)]
        @test all(norm(residual - reference_residual(hamiltonian, ρ)) < 1e-10
            for (residual, hamiltonian, ρ) in zip(residuals, hamiltonians, densities))
        gram_mat = HF._diis_gram(residuals)
        @test isapprox(gram_mat, reference_gram(residuals); atol = 1e-10)
        reordered = [typeof(residual)(tensors = [
            permute(block, reverse(Tuple(inds(block)))...) for block in residual.tensors
        ]) for residual in residuals]
        @test isapprox(HF._diis_gram([residuals[1], reordered[2], residuals[3]]), gram_mat; atol = 1e-10)
        residual_vectors = [HF._pack_diis_residual(residual, first(residuals)) for residual in residuals]
        @test isapprox(HF._diis_gram(residual_vectors), gram_mat; atol = 1e-10)
        coefficients = HF._diis_coefficients(gram_mat)
        system = [gram_mat -ones(3); -ones(1, 3) 0.0]
        @test isapprox(coefficients, (system\[zeros(3); -1.0])[1:3]; atol = 1e-9)
        extrapolated = HF._diis_extrapolate(hamiltonians, coefficients)
        reference = sum(coefficient * hamiltonian for (coefficient, hamiltonian) in zip(coefficients, hamiltonians))
        @test norm(extrapolated - reference) < 1e-10
        @test all(extrapolated.tensors) do block
            matrix = U._operator_matrix(block, U._operator_row_inds(block))
            isapprox(matrix, matrix'; atol = 1e-10)
        end
        # Common Hamiltonians must not suffer cancellation under large, signed weights.
        repeated = HF._diis_extrapolate(fill(first(hamiltonians), 3), [-5e9, 1.0, 5e9])
        @test norm(repeated - first(hamiltonians)) < 1e-10
        buffers = Dict{Int, Matrix{ComplexF64}}()
        saved = HF._diis_residual(hamiltonians[1], densities[1], buffers)
        snapshot = deepcopy(saved)
        HF._diis_residual(hamiltonians[2], densities[2], buffers)
        @test norm(saved - snapshot) == 0
        for _ in 1:3
            new_density = random_density(problem)
            hartree, fock = reference_interactions(problem, new_density)
            new_hamiltonian = bare_hamiltonian(problem) + hartree - fock
            residual = HF._diis_residual(new_hamiltonian, new_density)
            HF._advance_diis_history!(
                densities, residuals, hamiltonians, gram_mat, new_density, residual, new_hamiltonian;
                residual_vectors, template = first(hamiltonians)
            )
            @test isapprox(gram_mat, reference_gram(residuals); atol = 1e-10)
        end
    end
    @test isapprox(HF._diis_coefficients(zeros(3, 3)), fill(1/3, 3); atol = 1e-12)
    @test isapprox(HF._diis_coefficients(ones(3, 3)), fill(1/3, 3); atol = 1e-12)
    @test_throws ArgumentError HF._diis_coefficients(zeros(0, 0))
    # Resolving small history differences must not silently become averaging.
    residual_matrix = [1.0 1.0; 1e-7 -2e-7]
    gram_mat = residual_matrix' * residual_matrix
    for scale in (1e-20, 1.0, 1e20)
        coefficients = HF._diis_coefficients(scale * gram_mat)
        @test isapprox(coefficients, [2/3, 1/3]; atol = 1e-2)
        @test isapprox(sum(coefficients), 1; atol = 1e-12)
        @test abs((residual_matrix * coefficients)[2]) < 1e-9
    end
    # Direct residual least squares also resolve differences lost entirely in the Gram matrix.
    for delta in (1e-7, 1e-10), phase in (1.0, im)
        vectors = [ComplexF64[1, phase * delta], ComplexF64[1, -2phase * delta]]
        coefficients = HF._diis_coefficients(HF._diis_gram(vectors); residual_vectors = vectors)
        @test isapprox(coefficients, [2/3, 1/3]; atol = 1e-6)
        @test abs(sum(coefficient * residual[2] for (coefficient, residual) in zip(coefficients, vectors))) < 1e-6delta
    end
    vectors = fill(ComplexF64[1, 2], 3)
    coefficients = HF._diis_coefficients(HF._diis_gram(vectors); residual_vectors = vectors)
    @test all(isfinite, coefficients) && isapprox(sum(coefficients), 1; atol = 1e-12)
    almost_repeated = [ComplexF64[1, 0], ComplexF64[1, 1e-16], ComplexF64[1, -2e-16]]
    coefficients = HF._diis_coefficients(HF._diis_gram(almost_repeated); residual_vectors = almost_repeated)
    @test maximum(abs, coefficients) <= 1
    # A history may have more entries than the packed residual has components.
    vectors = [ComplexF64[value] for value in (1, 2, -1, 3)]
    coefficients = HF._diis_coefficients(HF._diis_gram(vectors); residual_vectors = vectors)
    @test abs(sum(coefficient * only(residual) for (coefficient, residual) in zip(coefficients, vectors))) < 1e-12
end

@testset "DIIS accepted-state convergence and annealing" begin
    for (kind, fixed_mu, history_length) in ((:uniform, false, 1), (:threefold, true, 3), (:ragged, false, 3))
        interacting = test_problem(kind)
        problem = HFProblem(
            hamiltonian = interacting.hamiltonian, interaction = NoInteraction(),
            hartree_treatment = NoHartree(), momentum_structure = interacting.momentum_structure,
            settings = interacting.settings
        )
        initial = random_density(problem)
        settings = (;
            filling_frac = fixed_mu ? nothing : 0.5, μ = fixed_mu ? 1.0 : nothing,
            history_length, preload_history = fill(initial, history_length)
        )
        # A single update solves a noninteracting problem exactly, even at the iteration limit.
        solution = run_solver(problem, DIISMethod(
            ; settings..., temperature = 0.12, max_iter = 1, termwise_tol = 1e-10
        ); store_ρs = true)
        @test solution.converged && solution.n_iter == 1
        @test last(solution.errors) <= 1e-10
        target = HF._density_from_hamiltonian(
            problem, bare_hamiltonian(problem);
            filling_frac = settings.filling_frac, μ0 = settings.μ, temperature = 0.12
        )
        @test norm(solution.ρ_final - target) < 1e-10
        @test norm(initial - solution.ρ_final) > 1e-4
        # Temperature changes must refresh occupations even with a single history entry.
        calls = Int[]
        schedule = iteration -> (push!(calls, iteration); 0.2/iteration)
        annealed = run_solver(problem, DIISMethod(
            ; settings..., temperature = schedule, max_iter = 3, termwise_tol = -1
        ); store_ρs = true)
        @test calls == [1, 2, 3]
        @test length(annealed.errors) == 3
        for iteration in 1:3
            target = HF._density_from_hamiltonian(
                problem, bare_hamiltonian(problem);
                filling_frac = settings.filling_frac, μ0 = settings.μ, temperature = 0.2/iteration
            )
            accepted_ρ = annealed.ρ_trace[iteration+1]
            @test residual_rms(accepted_ρ - target) < 1e-10
            @test isapprox(annealed.errors[iteration], residual_rms(target - accepted_ρ); atol = 1e-12)
        end
    end
end

@testset "DIIS convergence of commuting thermal occupations" begin
    for kind in (:uniform, :threefold, :ragged)
        template = test_problem(kind; multi = false)
        blocks = [begin
            irows = U._operator_row_inds(block)
            ITensor(Matrix(Diagonal([-0.01, 0.01])), irows..., prime.(irows)...)
        end for block in template.hamiltonian.tensors]
        hamiltonian = typeof(template.hamiltonian)(tensors = blocks)
        interaction = construct_central_interaction(q -> 0.18, template.settings)
        problem = HFProblem(; hamiltonian, interaction, hartree_treatment = NoHartree(),
            momentum_structure = template.momentum_structure, settings = template.settings)
        initial = get_noninteracting_state(problem; filling_frac = 0.5, temperature = 0.05)
        HF_hamiltonian = bare_hamiltonian(problem) + compute_hartree_tensor(problem, initial) - compute_fock_tensor(problem, initial)
        @test norm(HF._diis_residual(HF_hamiltonian, initial)) < 1e-12
        target = HF._density_from_hamiltonian(problem, HF_hamiltonian; filling_frac = 0.5, temperature = 0.05)
        @test norm(target - initial) > 1e-3
        result = run_solver(problem, DIISMethod(
            filling_frac = 0.5, temperature = 0.05, preload_history = fill(initial, 6),
            history_length = 6, max_iter = 30, termwise_tol = 1e-10
        ))
        @test result.converged
        hartree, fock = reference_interactions(problem, result.ρ_final)
        target = HF._density_from_hamiltonian(
            problem, bare_hamiltonian(problem) + hartree - fock;
            filling_frac = 0.5, temperature = 0.05
        )
        @test residual_rms(target - result.ρ_final) <= 1e-10
    end
end

@testset "DIIS annealing histories at a common temperature" begin
    for (kind, fixed_mu, projection) in ((:uniform, false, identity), (:fourfold, true, inplace_diagonal_projection), (:ragged, false, inplace_diagonal_projection))
        problem = test_problem(kind)
        initial = [random_density(problem) for _ in 1:3]
        temperature = iteration -> 0.2/iteration
        method = DIISMethod(
            ; filling_frac = fixed_mu ? nothing : 0.5, μ = fixed_mu ? 1.0 : nothing,
            temperature, projection, preload_history = initial, history_length = 3,
            max_iter = 3, termwise_tol = -1
        )
        result = run_solver(problem, method; store_ρs = true)
        trajectory, errors = reference_iteration(problem, initial, 3; solver = :DIIS, fixed_mu, projection, temperature)
        @test maximum(norm(actual - expected) for (actual, expected) in zip(result.ρ_trace, trajectory)) < 1e-7
        @test isapprox(result.errors, errors; atol = 1e-8)
    end
end

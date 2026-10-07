# Copy physical problem data while giving each problem independent caches.
function reference_problem(problem; reference_density=nothing, hamiltonian=problem.hamiltonian)
    return HFProblem(; hamiltonian, interaction=problem.interaction,
        hartree_treatment=problem.hartree_treatment,
        momentum_structure=problem.momentum_structure, settings=problem.settings,
        reference_density)
end

# Equivalent folded problems own different ITensor fold IDs; compare matrices.
function reference_density_distance(left, right)
    return maximum(zip(left.tensors, right.tensors)) do (a, b)
        norm(U._operator_matrix(a, U._operator_row_inds(a))-
             U._operator_matrix(b, U._operator_row_inds(b)))
    end
end

@testset "Filled-band reference projector" begin
    for kind in (:uniform, :ragged)
        problem = test_problem(kind)
        H0 = problem.hamiltonian
        rows = Tuple(values(problem.settings.iorbs))
        block_size = prod(dim, rows)
        for count in (0, block_size÷2, block_size)
            reference = filled_band_reference(H0, problem.settings; noccupied=count)
            @test typeof(reference) === typeof(H0)
            for (block, H0_block) in zip(reference.tensors, H0.tensors)
                projector = U._operator_matrix(block, rows)
                matrix = U._operator_matrix(H0_block, rows)
                @test isapprox(tr(projector), count; atol=1e-12)
                @test isapprox(projector*projector, projector; atol=1e-12)
                @test norm(matrix*projector-projector*matrix) < 1e-12
                @test isapprox(real(tr(matrix*projector)),
                    sum(eigvals(Hermitian(matrix))[1:count]); atol=1e-12)
            end
        end
        @test_throws ArgumentError filled_band_reference(H0, problem.settings; noccupied=-1)
        @test_throws ArgumentError filled_band_reference(H0, problem.settings; noccupied=block_size+1)
        short_H0 = typeof(H0)(tensors=H0.tensors[1:end-1])
        @test_throws DimensionMismatch filled_band_reference(short_H0, problem.settings; noccupied=1)
    end
    # These bands overlap in energy across k: global half filling is different
    # from filling the lowest band separately at every k.
    base = test_problem(:uniform; multi=false)
    rows = Tuple(values(base.settings.iorbs))
    blocks = [ITensor(Matrix(Diagonal([10.0idx, 10.0idx+1])), rows..., prime.(rows)...)
        for idx in eachindex(base.hamiltonian.tensors)]
    problem = reference_problem(base; hamiltonian=typeof(base.hamiltonian)(blocks))
    projector = filled_band_reference(problem.hamiltonian, problem.settings; noccupied=1)
    global_half = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.01)
    @test norm(projector-global_half) > 1
end

@testset "Reference validation, copying, and folding" begin
    base = test_problem(:uniform)
    reference = random_density(base)
    snapshot = deepcopy(reference)
    problem = reference_problem(base; reference_density=reference)
    reference.tensors .= (0.0reference).tensors
    @test norm(problem.reference_density-snapshot) == 0
    @test_throws DimensionMismatch reference_problem(base;
        reference_density=typeof(snapshot)(snapshot.tensors[1:end-1]))
    @test_throws ArgumentError reference_problem(base; reference_density=-snapshot)
    @test_throws ArgumentError reference_problem(base;
        reference_density=3half_filled_density(base.hamiltonian))
    incompatible = test_problem(:uniform)
    @test_throws ArgumentError reference_problem(base; reference_density=random_density(incompatible))
    for value in (NaN, Inf, im)
        invalid = deepcopy(snapshot)
        rows = Tuple(values(base.settings.iorbs))
        matrix = U._operator_matrix(first(invalid.tensors), rows)
        matrix[1,1] = value
        dims = map(dim, rows)
        invalid.tensors[1] = ITensor(reshape(matrix, dims..., dims...), rows..., prime.(rows)...)
        @test_throws ArgumentError reference_problem(base; reference_density=invalid)
    end
    for kind in (:threefold, :ragged)
        base = test_problem(kind)
        uniform_reference = filled_band_reference(base.hamiltonian, base.settings; noccupied=1)
        problem = reference_problem(base; reference_density=uniform_reference)
        @test norm(problem.cache.prepared_reference-fold_full_tensor(problem, uniform_reference)) < 1e-12
        # A folded reference from an equivalent problem has different fold IDs.
        folded_reference = fold_full_tensor(base, uniform_reference)
        folded_problem = reference_problem(base; reference_density=folded_reference)
        @test norm(folded_problem.cache.prepared_reference-
            fold_full_tensor(folded_problem, uniform_reference)) < 1e-12
        @test_throws ArgumentError reference_problem(test_problem(:uniform);
            reference_density=folded_reference)
    end
end

@testset "Reference self-energy and raw kernel linearity" begin
    for kind in (:uniform, :threefold, :ragged), treatment in (NoHartree(), FullHartree(), NeutralizingBackground())
        base = test_problem(kind; hartree=treatment, nonradial=true)
        reference = filled_band_reference(base.hamiltonian, base.settings; noccupied=1)
        problem = reference_problem(base; reference_density=reference)
        ref = problem.cache.prepared_reference
        H0 = bare_hamiltonian(problem)
        Href = compute_hartree_tensor(problem, ref)
        Kref = compute_fock_tensor(problem, ref)
        @test norm(U._assemble_mean_field(problem, H0, Href, Kref)-H0) < 1e-12
        rho = random_density(problem)
        H = compute_hartree_tensor(problem, rho)
        K = compute_fock_tensor(problem, rho)
        expected_H, expected_K = reference_interactions(problem, rho-ref)
        @test norm(U._assemble_mean_field(problem, H0, H, K)-(H0+expected_H-expected_K)) < 1e-12
        zero = 0.0rho
        @test norm(compute_fock_tensor(problem, zero)) == 0
        @test norm(compute_hartree_tensor(problem, zero)) == 0
        @test norm(compute_fock_tensor(problem, rho-ref)-(K-Kref)) < 1e-12
        @test norm(compute_hartree_tensor(problem, rho-ref)-(H-Href)) < 1e-12
        counterterm = U._reference_self_energy(problem)
        @test U._reference_self_energy(problem) === counterterm
        @test norm(problem.hamiltonian-base.hamiltonian) == 0
        original_bands, _ = get_noninteracting_bands(base)
        reference_bands, _ = get_noninteracting_bands(problem)
        @test original_bands == reference_bands
    end
end

@testset "Reference-aware solver trajectories, energies, and reconstructed bands" begin
    for case in ITERATION_CASES
        base = test_problem(case.kind)
        reference = filled_band_reference(base.hamiltonian, base.settings; noccupied=1)
        problem = reference_problem(base; reference_density=reference)
        initial = [random_density(problem) for _ in 1:3]
        for solver in (:SCF, :ODA, :DIIS)
            method = test_method(solver, initial;
                filling_frac=case.fixed_mu ? nothing : 0.5, μ=case.fixed_mu ? 1.0 : nothing,
                temperature=case.temperature, projection=case.projection,
                max_iter=3, termwise_tol=-1)
            result = run_solver(problem, method; store_ρs=true)
            trajectory, errors = reference_iteration(problem, initial, 3;
                solver, fixed_mu=case.fixed_mu, projection=case.projection,
                temperature=case.temperature)
            @test maximum(norm(actual-expected) for (actual, expected) in zip(result.ρ_trace, trajectory)) < 1e-7
            @test isapprox(result.errors, errors; atol=1e-8)
            if !case.fixed_mu
                @test all(isapprox(HF._density_trace(rho), HF._density_trace(last(initial)); atol=1e-8)
                    for rho in result.ρ_trace)
            end
            if solver == :ODA && case.temperature isa Real && case.projection === identity
                energies = [reference_energy(problem, rho; temperature=case.temperature, μ=method.μ)
                    for rho in result.ρ_trace]
                @test all(diff(energies) .<= 1e-9)
            end
            # Public reconstruction must use the identical physical HF Hamiltonian.
            key = Symbol("reference-$solver")
            preload_result(problem, key; ρ_final=result.ρ_final)
            energies, _ = get_interacting_bands(problem, SolverSettings(method=FetchPreload(), key=key))
            delta = result.ρ_final-problem.cache.prepared_reference
            H, K = reference_interactions(problem, delta)
            target_H = bare_hamiltonian(problem)+H-K
            expected, _ = case.kind == :uniform ? diagonalize_hamiltonian(problem, target_H) :
                diagonalize_folded_hamiltonian(problem, target_H)
            @test all(isapprox(actual, target; atol=1e-12) for (actual, target) in zip(energies, expected))
        end
    end
end

@testset "Reference subtraction preserves solver convergence contracts" begin
    for kind in (:uniform, :threefold, :ragged)
        base = test_problem(kind)
        # Fractional reference occupations are supported and remain fixed at
        # the construction temperature during annealing or subsequent solves.
        reference = get_noninteracting_state(base; filling_frac=0.5, temperature=0.12)
        problem = reference_problem(base; reference_density=reference)
        seed = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.12)
        for solver in (:SCF, :ODA, :DIIS)
            result = run_solver(problem, test_method(solver, [seed, seed];
                filling_frac=0.5, temperature=0.12, max_iter=100, termwise_tol=1e-8))
            @test result.converged && result.n_iter == 1
            @test residual_rms(reference_target(problem, result.ρ_final)-result.ρ_final) <= 1e-8
        end
        # A zero reference gives the original trajectories and convergence flags.
        zero_problem = reference_problem(base; reference_density=0.0base.hamiltonian)
        uniform_problem = HFProblem(hamiltonian=base.hamiltonian,
            interaction=base.interaction, hartree_treatment=base.hartree_treatment,
            momentum_structure=UniformMomentum(), settings=base.settings)
        seed = get_noninteracting_state(uniform_problem; filling_frac=0.5, temperature=0.12)
        for solver in (:SCF, :ODA, :DIIS)
            method = test_method(solver, [seed, seed]; filling_frac=0.5,
                temperature=0.12, max_iter=100, termwise_tol=1e-8)
            original = run_solver(base, method; store_ρs=true)
            zero_result = run_solver(zero_problem, method; store_ρs=true)
            @test original.converged == zero_result.converged
            @test original.n_iter == zero_result.n_iter
            @test original.errors == zero_result.errors
            @test all(reference_density_distance(left, right) == 0
                for (left, right) in zip(original.ρ_trace, zero_result.ρ_trace))
        end
        # A band projector of different filling changes the SCF map; all three
        # methods must still satisfy their unchanged convergence criterion.
        projector_problem = reference_problem(base; reference_density=
            filled_band_reference(base.hamiltonian, base.settings; noccupied=1))
        for solver in (:SCF, :ODA, :DIIS)
            result = run_solver(projector_problem, test_method(solver, [seed, seed];
                filling_frac=0.5, temperature=0.12, max_iter=100, termwise_tol=1e-8))
            @test result.converged
            @test residual_rms(reference_target(projector_problem, result.ρ_final)-result.ρ_final) <= 1e-8+1e-12
            @test isapprox(HF._density_trace(result.ρ_final),
                0.5get_num_gridpoints(base.settings.momentum_grid)*prod(dim, values(base.settings.iorbs)); atol=1e-8)
        end
    end
end

@testset "Reference-aware ODA line derivatives" begin
    for kind in (:uniform, :threefold, :ragged)
        base = test_problem(kind)
        problem = reference_problem(base;
            reference_density=filled_band_reference(base.hamiltonian, base.settings; noccupied=1))
        old, new = random_density(problem), random_density(problem)
        delta = new-old
        H, K = reference_interactions(problem, old-problem.cache.prepared_reference)
        mean_field = bare_hamiltonian(problem)+H-K
        dH, dK = reference_interactions(problem, delta)
        a = trace_product(delta, mean_field)
        b = trace_product(delta, dH-dK)
        baseline = reference_energy(problem, old)
        for fraction in (0.1, 0.4, 1.0)
            @test isapprox(reference_energy(problem, old+fraction*delta)-baseline,
                a*fraction+b*fraction^2/2; atol=1e-9)
        end
        step = HF._oda_step(problem, old, new, mean_field)
        @test reference_energy(problem, step.rho) <= baseline+1e-10
        @test norm(step.dF-dK) < 1e-12
        @test norm(step.dH-dH) < 1e-12
    end
end

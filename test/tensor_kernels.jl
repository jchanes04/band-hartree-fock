@testset "Packed interactions and conservation" begin
    for kind in (:uniform, :threefold, :fourfold, :ragged), nonradial in (false, true), hartree_treatment in (FullHartree(), NoHartree(), NeutralizingBackground())
        @testset "$kind nonradial=$nonradial $(typeof(hartree_treatment))" begin
            problem = test_problem(kind; hartree = hartree_treatment, nonradial)
            ρ = random_density(problem; physical = false)
            if kind != :uniform
                # Interaction geometry is constructed with folding, before any workspace.
                get_folding_indices(problem)
                folding = problem.cache.momentum_folding
                @test length(folding.RBZ_momentum_indices) == length(folding.folding_indices)
                @test !isempty(folding.sources)
                sources = deepcopy(folding.sources)
            end
            workspace = U.interaction_workspace(problem)
            if kind != :uniform
                other_workspace = U.interaction_workspace(problem)
                @test workspace.folding === other_workspace.folding === folding
                @test workspace.source_real !== other_workspace.source_real
                @test folding.sources == sources
            end
            reference_hartree, reference_fock = reference_interactions(problem, ρ)
            hartree = compute_hartree_tensor(problem, ρ; workspace)
            fock = compute_fock_tensor(problem, ρ; workspace)
            @test norm(hartree - reference_hartree) < 1e-10
            @test norm(fock - reference_fock) < 1e-10
            @test norm(compute_fock_tensor(problem, ρ) - reference_fock) < 1e-10
            # Reusing numeric buffers cannot alter prior results or snapshots.
            snapshot = deepcopy(fock)
            compute_fock_tensor(problem, 0.3ρ; workspace)
            @test norm(fock - snapshot) == 0
            other_ρ = random_density(problem; physical = false)
            mixed_fock = compute_fock_tensor(problem, 0.4ρ + 0.6other_ρ; workspace)
            other_fock = compute_fock_tensor(problem, other_ρ; workspace)
            @test norm(mixed_fock - (0.4fock + 0.6other_fock)) < 1e-10
            if kind == :ragged
                @test length(unique(dim.(get_folding_indices(problem)))) > 1
            end
            # Required for the quadratic energy derivative and Hermitian HF.
            response = hartree - fock
            other_response = compute_hartree_tensor(problem, other_ρ; workspace = workspace) - compute_fock_tensor(problem, other_ρ; workspace = workspace)
            @test isapprox(trace_product(ρ, other_response), trace_product(other_ρ, response); atol = 1e-9, rtol = 1e-10)
            for block in response.tensors
                matrix = U._operator_matrix(block, U._operator_row_inds(block))
                @test norm(matrix - matrix') < 1e-10
            end
        end
    end
end

@testset "Eigenvectors, density matrices, and initial filling" begin
    for kind in (:uniform, :threefold, :fourfold, :ragged)
        problem = test_problem(kind)
        H0 = bare_hamiltonian(problem)
        bands = H0 isa FullTensor ? diagonalize_hamiltonian(problem, H0) : diagonalize_folded_hamiltonian(problem, H0)
        energies, wavefunctions = bands[1], bands[2]
        occupations = [[n_F(energy, 0.7, 0.13) for energy in block_energies] for block_energies in energies]
        ρ = construct_density_matrix_tensor(problem, wavefunctions, occupations)
        for (H0_block, wavefunction, block_energies, block_occupations, ρ_block) in
            zip(H0.tensors, wavefunctions, energies, occupations, ρ.tensors)
            irows = U._operator_row_inds(H0_block)
            band_index = uniqueind(wavefunction, irows)
            eigenvectors = reshape(Array(wavefunction, irows..., band_index), length(block_energies), length(block_energies))
            @test issorted(block_energies)
            @test norm(eigenvectors' * eigenvectors - I) < 1e-10
            @test norm(eigenvectors * Diagonal(block_energies) * eigenvectors' - U._operator_matrix(H0_block, irows)) < 1e-10
            @test norm(eigenvectors * Diagonal(block_occupations) * eigenvectors' - U._operator_matrix(ρ_block, irows)) < 1e-10
        end
        num_states = get_num_gridpoints(problem.settings.momentum_grid) * prod(dim, values(problem.settings.iorbs))
        for filling_frac in (0.0, 0.23, 0.5, 1.0)
            initial = get_noninteracting_state(problem; filling_frac, temperature = 0.13)
            @test isapprox(HF._density_trace(initial), filling_frac * num_states; atol = 1e-8)
            @test isfinite(HF._density_entropy(initial))
        end
    end
end


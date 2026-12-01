@testset "Grids and noninteracting states" begin
    @testset "Momentum domains and integration weights" begin
        lattice = LatticeBZ((SVector(4.0, 0.0), SVector(1.0, 3.0)))
        basis = (SVector(0.2, 0.0), SVector(0.05, 0.3))
        for (grid, weight, periodic) in (
            (construct_parallelogram_grid(lattice, (3, 4)), 1/12, true),
            (construct_parallelogram_grid(ContinuumDomain{2}(), (3, 3); grid_basis=basis), 0.06/(2pi)^2, false))
            @test get_momentum_weight(grid) ≈ weight
            @test grid.wrap_edges == periodic
            @test length(collect(get_momentum_gridpoints(grid))) == get_num_gridpoints(grid)
        end
        triangular = construct_triangular_grid(ContinuumDomain{2}(), 2, 0.2)
        @test get_num_gridpoints(triangular) == 19
        @test get_momentum_weight(triangular) ≈ sqrt(3)/2*0.2^2/(2pi)^2
        @test wrap_to_BZ(SVector(4.5, 0.0), lattice) ≈ SVector(0.5, 0.0)
        degenerate = construct_parallelogram_grid(ContinuumDomain{2}(), (3, 3);
            grid_basis=(SVector(0.2, 0.0), SVector(0.4, 0.0)))
        @test_throws ArgumentError get_momentum_weight(degenerate)
    end

    @testset "Block construction, eigensystems, and occupations" begin
        for kind in (:uniform, :ragged)
            problem = test_problem(kind; multi=false)
            grid, orb = problem.settings.momentum_grid, problem.settings.iorbs.orb
            built = build_full_tensor(problem.settings) do k, _
                ITensor(ComplexF64[k[1] 0.2im; -0.2im k[2]], orb, orb')
            end
            @test all(zip(built.tensors, get_momentum_gridpoints(grid))) do (block, (_, k))
                Array(block, orb, orb') ≈ ComplexF64[k[1] 0.2im; -0.2im k[2]]
            end
            energies, states = get_noninteracting_bands(problem; folded=false)
            @test all(issorted, energies)
            @test all(zip(problem.hamiltonian.tensors, energies, states)) do (block, e, state)
                band = uniqueind(state, orb)
                vectors = Array(state, orb, band)
                isapprox(vectors'vectors, I; atol=1e-12) &&
                    isapprox(vectors*Diagonal(e)*vectors', Array(block, orb, orb'); atol=1e-12)
            end
            ik = first(get_momentum_gridpoints(grid))[1]
            @test get_noninteracting_spectrum_at_k(problem, ik) ≈ first(energies)
            @test get_noninteracting_spectrum_at_k(problem, ik) === get_noninteracting_spectrum_at_k(problem, ik)
            for filling in (0.0, 0.37, 1.0)
                rho = get_noninteracting_state(problem; filling_frac=filling, temperature=0.12)
                @test density_trace(rho) ≈ filling*sum(length, energies) atol=1e-9
                @test density_is_physical(rho)
            end
            rho = get_noninteracting_state(problem; μ0=0.7, temperature=0.12, folded=false)
            @test density_trace(rho) ≈ sum(sum(n_F.(e, 0.7, 0.12)) for e in energies)
        end
    end

    @testset "Folding defaults and independent band caches" begin
        for kind in (:fourfold, :ragged)
            problem = test_problem(kind; multi=false)
            # Exercise both call orders of the formerly conflicting getters.
            if kind == :fourfold
                original = get_noninteracting_bands(problem; folded=false)
                folded = get_noninteracting_bands(problem)
            else
                folded = get_noninteracting_bands(problem)
                original = get_noninteracting_bands(problem; folded=false)
            end
            @test get_noninteracting_bands(problem; folded=false) === original
            @test get_noninteracting_bands(problem; folded=true) === folded
            @test sort(vcat(original[1]...)) ≈ sort(vcat(folded[1]...))
            rho = get_noninteracting_state(problem; filling_frac=0.37, temperature=0.12)
            unfolded = get_noninteracting_state(problem; filling_frac=0.37, temperature=0.12, folded=false)
            @test rho isa FullFoldedTensor
            @test norm(rho-fold_full_tensor(problem, unfolded)) < 1e-10
            if kind == :ragged
                @test length(unique(dim.(get_folding_indices(problem)))) > 1
            end
        end
        uniform = test_problem(:uniform; multi=false)
        @test get_noninteracting_bands(uniform) === get_noninteracting_bands(uniform; folded=false)
        @test_throws ArgumentError get_noninteracting_bands(uniform; folded=true)
    end

    @testset "Clustered spectra produce admissible densities" begin
        # Production-size numerical stress runs belong in scripts/performance/.
        n = 32
        vectors = Matrix(qr(randn(ComplexF64, n, n)).Q)
        levels = repeat([-40.0, 40.0]; inner=n÷2) .+ 1e-11randn(n)
        orb = Index(n, "clustered")
        grid = construct_parallelogram_grid(LatticeBZ((SVector(2pi),)), (1,))
        settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=nothing)
        hamiltonian = FullTensor{1}([ITensor(vectors*Diagonal(levels)*vectors', orb, orb')])
        problem = HFProblem(; hamiltonian, settings, interaction=NoInteraction(),
            hartree_treatment=NoHartree(), momentum_structure=UniformMomentum())
        rho = get_noninteracting_state(problem; filling_frac=0.5, temperature=1.0)
        @test density_is_physical(rho)
        @test density_trace(rho) ≈ n/2 atol=1e-11
    end
end

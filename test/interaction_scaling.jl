# Build a uniform two-orbital problem without band-structure contributions.
function scaling_problem(grid::BHF.MomentumGrid{D,N}, potential; radial = true) where {D,N}
    orb = Index(2, "scaling")
    settings = ProblemSettings(iorbs = (orb = orb,), momentum_grid = grid, params = nothing)
    blocks = [ITensor(zeros(2, 2), orb, orb') for _ in 1:get_num_gridpoints(grid)]
    interaction = radial ? construct_central_interaction(potential, settings) :
        construct_momentum_conserving_interaction(potential, settings)
    problem = HFProblem(hamiltonian = FullTensor{N}(blocks), interaction = interaction,
        hartree_treatment = FullHartree(), momentum_structure = UniformMomentum(), settings = settings)
    return problem, orb
end

@testset "Momentum weights and physical interaction units" begin
    continuum = ContinuumDomain{2}()
    lattice = LatticeBZ((SVector(4.0, 0.0), SVector(1.0, 3.0)))
    basis = (SVector(0.2, 0.0), SVector(0.05, 0.3))
    cases = [
        (construct_parallelogram_grid(continuum, (3, 3); grid_basis = basis), 0.06/(2pi)^2),
        (construct_triangular_grid(continuum, 2, 0.2), sqrt(3)/2 * 0.2^2/(2pi)^2),
        (construct_parallelogram_grid(lattice, (3, 4)), 1/12),
        (construct_parallelogram_grid(lattice, (3, 3); grid_basis = basis), 0.06/12),
        (construct_triangular_grid(lattice, 1, 0.2), sqrt(3)/2 * 0.2^2/12),
        (construct_parallelogram_grid(ContinuumDomain{1}(), (3,); grid_basis = (SVector(0.2),)), 0.2/(2pi)),
        (construct_parallelogram_grid(LatticeBZ((SVector(5.0),)), (7,)), 1/7),
        (construct_parallelogram_grid(ContinuumDomain{3}(), (2, 2, 2);
            grid_basis = (SVector(0.2, 0.0, 0.0), SVector(0.0, 0.3, 0.0), SVector(0.0, 0.0, -0.4))), 0.024/(2pi)^3),
    ]
    matrix = ComplexF64[0.6 0.1+0.2im; 0.1-0.2im 0.4]
    for (grid, expected_weight) in cases, radial in (true, false)
        @test isapprox(get_momentum_weight(grid), expected_weight; rtol = 1e-14)
        problem, orb = scaling_problem(grid, q -> 2.0; radial)
        @test all(==(2.0), problem.interaction.values)
        rho = typeof(problem.hamiltonian)([ITensor(matrix, orb, orb') for _ in problem.hamiltonian.tensors])
        hartree, fock = compute_hartree_tensor(problem, rho), compute_fock_tensor(problem, rho)
        scale = 2 * get_num_gridpoints(grid) * expected_weight
        @test all(block -> isapprox(Array(block, orb, orb'), scale * matrix; atol = 1e-12), fock.tensors)
        @test all(block -> isapprox(Array(block, orb, orb'), scale * Matrix{Float64}(I, 2, 2); atol = 1e-12), hartree.tensors)
    end
    degenerate = construct_parallelogram_grid(continuum, (3, 3);
        grid_basis = (SVector(0.2, 0.0), SVector(0.4, 0.0)))
    @test_throws ArgumentError get_momentum_weight(degenerate)
    @test_throws ArgumentError get_momentum_weight(construct_triangular_grid(continuum, 1, 0.0))
    bad_bz = LatticeBZ((SVector(1.0, 0.0), SVector(2.0, 0.0)))
    @test_throws ArgumentError get_momentum_weight(construct_parallelogram_grid(bad_bz, (3, 3); grid_basis = basis))
end

@testset "Empty cutoff extensions retain interaction strength" begin
    for domain in (ContinuumDomain{2}(), LatticeBZ((SVector(4.0, 0.0), SVector(0.0, 4.0))))
        responses = []
        for layers in (1, 2)
            grid = construct_triangular_grid(domain, layers, 0.2)
            problem, orb = scaling_problem(grid, q -> 1.5)
            rho = typeof(problem.hamiltonian)([ITensor(Matrix{Float64}(I, 2, 2) * (idx == 1), orb, orb')
                for idx in eachindex(problem.hamiltonian.tensors)])
            push!(responses, (Array(first(compute_hartree_tensor(problem, rho).tensors), orb, orb'),
                Array(first(compute_fock_tensor(problem, rho).tensors), orb, orb')))
        end
        @test responses[1][1] ≈ responses[2][1]
        @test responses[1][2] ≈ responses[2][2]
    end
end

@testset "2D electron-gas exchange with an unscaled Fourier potential" begin
    spacing = 0.06
    grid = construct_parallelogram_grid(ContinuumDomain{2}(), (41, 41);
        grid_basis = (SVector(spacing, 0.0), SVector(0.0, spacing)))
    # kF = e^2/epsilon = 1; integrate the q=0 singularity over a square cell.
    potential(q) = q == 0 ? 8pi*log(1 + sqrt(2))/spacing : 2pi/q
    problem, orb = scaling_problem(grid, potential)
    rho = typeof(problem.hamiltonian)([ITensor(Matrix{Float64}(I, 2, 2) * (norm(k) <= 1), orb, orb')
        for (_, k) in get_momentum_gridpoints(grid)])
    exchange = compute_fock_tensor(problem, rho)
    energy_per_particle = -real_inner(rho, exchange)/(2HF._density_trace(rho))
    @test isapprox(energy_per_particle, -4/(3pi); rtol = 0.01)
end

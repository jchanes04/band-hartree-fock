using BandHartreeFock.Analysis
const ANALYSIS = BandHartreeFock.Analysis

function chern_test_problem(; dims = (7, 5), periodic = true)
    # A two-band lattice Hamiltonian with a nontrivial occupied-band Chern
    # number exercises complex eigenstates and periodic boundary plaquettes.
    domain = LatticeBZ((SVector(2π, 0.0), SVector(0.0, 2π)))
    grid = construct_parallelogram_grid(domain, dims; k_rads = periodic ? nothing : (2.0, 2.0))
    orbital = Index(2, "berry orbital")
    settings = ProblemSettings(iorbs = (orbital = orbital,), momentum_grid = grid, params = nothing)
    blocks = [begin
        dx, dy = sin(k[1]), sin(k[2])
        dz = -1 + cos(k[1]) + cos(k[2])
        ITensor(ComplexF64[dz dx - im*dy; dx + im*dy -dz], orbital, orbital')
    end for (_, k) in get_momentum_gridpoints(grid)]
    return HFProblem(hamiltonian = FullTensor{2}(blocks), interaction = NoInteraction(),
        settings = settings, momentum_structure = UniformMomentum(), hartree_treatment = NoHartree())
end

@testset "Chern numbers from block wavefunctions" begin
    for periodic in (false, true)
        problem = chern_test_problem(; periodic)
        bands = FixedBandSelection([1])
        field = compute_berry_curvature(problem; band_selection = bands)
        flux, matrix = compute_chern_number(problem, bands)
        @test size(matrix) == (periodic ? (7, 5) : (6, 4))
        @test matrix ≈ permutedims(field.matrix)
        @test flux ≈ sum(matrix)
        periodic && @test abs(flux) ≈ 1.0
        @test compute_chern_number(problem) == (flux, matrix)

        solver = SolverSettings(method = HF.FetchPreload(), key = :chern_test)
        # A different cached Hamiltonian ensures the solver overload actually
        # consumes interacting blocks rather than reusing the bare spectrum.
        inverted = FullTensor{2}([-block for block in problem.hamiltonian.tensors])
        problem.cache.interacting_bands[solver.key] = diagonalize_hamiltonian(problem, inverted)
        interacting = compute_berry_curvature(problem, solver; band_selection = bands)
        interacting_flux, interacting_matrix = compute_chern_number(problem, solver, bands)
        @test interacting_matrix ≈ permutedims(interacting.matrix)
        @test interacting_flux ≈ -flux
        @test compute_chern_number(problem, solver) == (interacting_flux, interacting_matrix)
        full_flux, _ = compute_chern_number(problem, FixedBandSelection([1, 2]))
        @test abs(full_flux) < 1e-12
    end
end

@testset "Topology validation and singular overlaps" begin
    problem = chern_test_problem()
    for bands in (Int[], [0], [3], [1, 1])
        selection = FixedBandSelection(bands)
        @test_throws ArgumentError compute_berry_curvature(problem; band_selection = selection)
        @test_throws ArgumentError compute_chern_number(problem, selection)
    end
    # Orthogonal neighbors make the selected bundle undefined, so both the
    # affected local flux and its total must propagate NaN.
    energies, states = get_noninteracting_bands(problem)
    orbital = problem.settings.iorbs.orbital
    band = uniqueind(states[1], orbital)
    states[1] = ITensor(ComplexF64[1 0; 0 1], orbital, band)
    states[2] = ITensor(ComplexF64[0 1; 1 0], orbital, band)
    field = compute_berry_curvature(problem)
    @test isnan(field.matrix[1, 1])
    @test isnan(first(compute_chern_number(problem)))

    grid = construct_parallelogram_grid(ContinuumDomain{1}(), (3,);
        grid_basis = (SVector(0.5),))
    settings = ProblemSettings(iorbs = (orbital = orbital,), momentum_grid = grid, params = nothing)
    line = HFProblem(hamiltonian = FullTensor{1}(problem.hamiltonian.tensors[1:3]),
        interaction = NoInteraction(), settings = settings, momentum_structure = UniformMomentum(),
        hartree_treatment = NoHartree())
    @test_throws ArgumentError compute_berry_curvature(line)
    @test_throws ArgumentError compute_chern_number(line)
end

@testset "Folded and triangular curvature data" begin
    for kind in (:fourfold, :ragged)
        problem = test_problem(kind; multi = false)
        solver = SolverSettings(method = HF.FetchPreload(), key = :folded_curvature)
        energies, states, _ = diagonalize_folded_hamiltonian(problem,
            fold_full_tensor(problem, problem.hamiltonian))
        problem.cache.interacting_bands[solver.key] = (energies, states)
        bare = compute_berry_curvature(problem)
        interacting = compute_berry_curvature(problem, solver)
        @test bare.matrix === nothing
        @test length(bare.points) == length(interacting.points)
        # Triangulation order (and diagonals of cocircular cells) can vary.
        # Compare the common-basis frames underlying both computations.
        bare_frames = ANALYSIS._berry_frames(problem, ANALYSIS._band_data(problem), [1])
        interacting_frames = ANALYSIS._berry_frames(problem, ANALYSIS._band_data(problem, solver), [1])
        @test all(isapprox.(bare_frames, interacting_frames))
        @test_throws ArgumentError compute_chern_number(problem)
        @test_throws ArgumentError compute_chern_number(problem, solver)
        for unfolded in (false, true)
            field = compute_berry_curvature(problem, solver; unfolded)
            @test length(field.points) == length(field.values)
            @test all(x -> isnan(x) || abs(x) <= 0.5, field.values)
        end
        if kind == :ragged
            highest = FixedBandSelection([maximum(length, energies)])
            field = compute_berry_curvature(problem, solver; band_selection = highest)
            @test any(isnan, field.values)
            unfolded = compute_berry_curvature(problem; unfolded = true)
            @test unfolded.matrix === nothing
            @test length(unfolded.values) == length(get_grid_triangles(problem.settings.momentum_grid))
        end
    end
end

@testset "Berry flux and gauge invariance" begin
    problem = chern_test_problem()
    field = compute_berry_curvature(problem)
    @test size(field.matrix) == (5, 7)
    @test abs(sum(field.values)) ≈ 1.0
    other = compute_berry_curvature(problem;
        band_selection = BHF.Analysis.FixedBandSelection([2]))
    @test sum(field.values) ≈ -sum(other.values)
    both = compute_berry_curvature(problem;
        band_selection = BHF.Analysis.FixedBandSelection([1, 2]))
    @test all(abs.(both.values) .< 1e-12)
    samples = ANALYSIS._band_data(problem)
    frames = ANALYSIS._berry_frames(problem, samples, [1])
    gauged = [frame * cis(0.37i) for (i, frame) in enumerate(frames)]
    @test ANALYSIS._berry_flux(frames, (1, 2, 9, 8)) ≈ ANALYSIS._berry_flux(gauged, (1, 2, 9, 8))
    @test isnan(ANALYSIS._berry_flux([zeros(ComplexF64, 2, 1), ones(ComplexF64, 2, 1)], (1, 2)))
end


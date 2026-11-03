ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
using BandHartreeFock.Plotting, Plots
const PLOT = BandHartreeFock.Plotting

# Deterministic dispersions make coordinates, coloring, weights, and contours
# independently checkable without running a nonlinear solver for each plot.
function plotting_problem(kind; folded = false, layers = 1)
    domain = ContinuumDomain{2}()
    grid = if kind == :triangular || kind == :rotated
        construct_triangular_grid(domain, layers, 0.5;
            offset_angle = kind == :rotated ? π / 9 : 0.0)
    else
        basis = kind == :skew ? (SVector(0.5, 0.0), SVector(0.2, 0.5)) :
            (SVector(0.5, 0.0), SVector(0.0, 0.5))
        construct_parallelogram_grid(domain, (5, 3); grid_basis = basis)
    end
    orbital = Index(2, "orbital")
    settings = ProblemSettings(iorbs = (orbital = orbital,), momentum_grid = grid, params = nothing)
    blocks = [ITensor(Matrix(Diagonal([k[1] + 2k[2], 4.0 + k[1] + 2k[2]])),
        orbital, orbital') for (_, k) in get_momentum_gridpoints(grid)]
    H0 = grid isa BHF.TriangularGrid ? FullTensor{1}(blocks) : FullTensor{2}(blocks)
    angle = kind == :rotated ? π / 9 : 0.0
    problem = HFProblem(hamiltonian = H0, settings = settings,
        interaction = construct_central_interaction(k -> 0.0, settings),
        momentum_structure = folded ? FoldedMomentum(Qs = (0.5SVector(cos(angle), sin(angle)),), truncation_limit = 2) : UniformMomentum(),
        hartree_treatment = NoHartree())
    # A cached, deterministic interacting spectrum also exercises folded
    # component extraction without making solver convergence part of this test.
    spectrum = if folded
        energies, states, _ = diagonalize_folded_hamiltonian(problem, fold_full_tensor(problem, H0))
        (energies, states)
    else
        get_noninteracting_bands(problem)
    end
    solver = SolverSettings(method = BHF.HartreeFock.FetchPreload(), key = :plot_test)
    problem.cache.interacting_bands[solver.key] = spectrum
    operator = ITensor(Matrix(Diagonal([1.0, -1.0])), orbital, orbital')
    return problem, solver, operator
end

@testset "Plotting display modes" begin
    kinds = haskey(ENV, "BHF_PLOT_TEST_GRID") ? (Symbol(ENV["BHF_PLOT_TEST_GRID"]),) :
        (:rectangular, :skew, :triangular, :rotated)
    fold_modes = haskey(ENV, "BHF_PLOT_TEST_FOLDED") ? (ENV["BHF_PLOT_TEST_FOLDED"] == "true",) : (false, true)
    for kind in kinds, folded in fold_modes
        problem, solver, operator = plotting_problem(kind; folded)
        axis = kind in (:triangular, :rotated) ? TriangularAxis(VertexAxis, 1) : 1
        for interacting in (false, true), unfolded in (folded ? (false, true) : (false,))
            arguments = interacting ? (problem, solver) : (problem,)
            kwargs = (unfolded = unfolded, plot_kwargs = (title = "custom",))
            for (label, call) in (
                :slice => () -> plot_bands_along_grid_slice(arguments..., axis;
                    kwargs..., band_nums = [1], band_color_operator = operator, interpolation_resolution = 3),
                :direction => () -> plot_bands_along_direction(arguments..., (1.0, 0.4);
                    kwargs..., band_nums = [1], band_color_operator = operator, interpolation_resolution = 3),
                :kaxis => () -> plot_bands_along_kaxis(arguments..., 1;
                    kwargs..., band_nums = [1], interpolation_resolution = 3),
                :surface => () -> plot_3d_band_structure(arguments...;
                    kwargs..., interpolation_resolution = 3),
                :occupancy => () -> plot_filled_states_plane(arguments..., 0.4; kwargs...),
                :mu_occupancy => () -> plot_μ_occupied_states_plane(arguments..., 0.0; kwargs...),
                :fermi => () -> plot_filled_fermi_surface(arguments..., 0.4; kwargs...),
                :mu_fermi => () -> plot_μ_occupied_fermi_surface(arguments..., 0.0; kwargs...),
                :berry => () -> plot_berry_curvature(arguments...; kwargs..., interpolation_resolution = 3),
                :simple_berry => () -> plot_simple_berry_curvature(arguments...; kwargs...))
                @testset "$kind folded=$folded interacting=$interacting unfolded=$unfolded $label" begin
                    plt = call()
                    @test plt isa Plots.Plot
                    @test plt[1][:title] == "custom"
                end
            end
        end
    end
end

@testset "Plot coordinates and physical values" begin
    problem, solver, operator = plotting_problem(:rectangular)
    slice = plot_bands_along_grid_slice(problem, 1; band_nums = [2], band_color_operator = operator)
    @test slice.series_list[1][:x] ≈ [-1.0, -0.5, 0.0, 0.5, 1.0]
    @test slice.series_list[1][:y] ≈ [3.0, 3.5, 4.0, 4.5, 5.0]
    @test slice.series_list[1][:line_z] ≈ fill(-1.0, 5)
    surface_plot = plot_3d_band_structure(problem; band_num = 1)
    z = surface_plot.series_list[1][:z].surf
    @test size(z) == (3, 5)
    @test z ≈ [x + 2y for y in [-0.5, 0, 0.5], x in [-1.0, -0.5, 0, 0.5, 1.0]]
    @test plot_bands_along_kaxis(problem, solver, 2; interpolation_resolution = 7) isa Plots.Plot
    @test_throws ArgumentError plot_bands_along_direction(problem, (0.0, 0.0))
    @test_throws ArgumentError plot_bands_along_direction(problem, (NaN, 1.0))
    @test_throws ArgumentError plot_bands_along_direction(problem, (1.0, 0.0); interpolation_resolution = 1)
    @test_throws ArgumentError plot_bands_along_grid_slice(problem, 3)
    @test_throws ArgumentError plot_3d_band_structure(problem; band_num = 0)
    @test_throws ArgumentError plot_filled_states_plane(problem, 1.2)
    empty_plot = plot_filled_states_plane(problem, 0)
    full_plot = plot_filled_states_plane(problem, 1)
    @test all(iszero, empty_plot.series_list[1][:markeralpha])
    @test all(isone, full_plot.series_list[1][:markeralpha])
    @test plot_μ_occupied_states_plane(problem, 0.0; T = 0) isa Plots.Plot
    # An affine dispersion has an open straight Fermi contour, not a polygon.
    fermi = plot_μ_occupied_fermi_surface(problem, 0.1)
    @test !isempty(fermi.series_list)
    for series in fermi.series_list
        @test series[:x] .+ 2series[:y] ≈ fill(0.1, length(series[:x]))
        @test (first(series[:x]), first(series[:y])) != (last(series[:x]), last(series[:y]))
    end
    field = BHF.Analysis.compute_berry_curvature(problem)
    @test all(iszero, field.values)
end

@testset "Ragged folding and spectral weights" begin
    problem, solver, _ = plotting_problem(:triangular; folded = true, layers = 2)
    samples = PLOT._band_samples(problem, solver; unfolded = true)
    @test all(isapprox.(vec(sum(samples.W; dims = 2)), 2.0))
    @test sum(length, samples.energies) == 2get_num_gridpoints(problem.settings.momentum_grid)
    @test length(unique(length.(samples.energies))) > 1
    @test PLOT._plot_filling_μ(problem, solver, 0.4; unfolded = true) ≈
        PLOT._plot_filling_μ(problem, solver, 0.4; unfolded = false)
    bare = PLOT._band_samples(problem, nothing; unfolded = true)
    @test bare.E[:, 1] ≈ [k[1] + 2k[2] for (_, k) in get_momentum_gridpoints(problem.settings.momentum_grid)]
    @test plot_bands_along_grid_slice(problem, solver, TriangularAxis(EdgeAxis, 2);
        unfolded = true, band_nums = [maximum(length, samples.energies)]) isa Plots.Plot
end

@testset "Contour degeneracies and joining" begin
    segment = PLOT.triangle_contour_segment((0, 0), (1, 0), (0, 1), 0, -1, 1, 0)
    @test segment !== nothing
    @test (0.0, 0.0) in (segment.p1, segment.p2)
    @test PLOT.triangle_contour_segment((0, 0), (1, 0), (0, 1), 0, 0, 0, 0) === nothing
    segments = [PLOT.ContourSegment((1, 0), (2, 0)),
        PLOT.ContourSegment((0, 0), (1, 0)), PLOT.ContourSegment((2, 0), (3, 0))]
    contours = PLOT.connect_contour_segments(segments)
    @test length(contours) == 1
    @test first(contours) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    push!(segments, PLOT.ContourSegment((2, 0), (1, 0)))
    @test PLOT.connect_contour_segments(segments) == contours
end

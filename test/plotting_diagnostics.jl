@testset "Berry flux and gauge invariance" begin
    # A two-band lattice Hamiltonian with a nontrivial occupied-band Chern
    # number exercises complex eigenstates and periodic boundary plaquettes.
    domain = LatticeBZ((SVector(2π, 0.0), SVector(0.0, 2π)))
    grid = construct_parallelogram_grid(domain, (7, 5))
    orbital = Index(2, "berry orbital")
    settings = ProblemSettings(iorbs = (orbital = orbital,), momentum_grid = grid, params = nothing)
    blocks = [begin
        dx, dy = sin(k[1]), sin(k[2])
        dz = -1 + cos(k[1]) + cos(k[2])
        ITensor(ComplexF64[dz dx - im*dy; dx + im*dy -dz], orbital, orbital')
    end for (_, k) in get_momentum_gridpoints(grid)]
    problem = HFProblem(hamiltonian = FullTensor{2}(blocks), interaction = NoInteraction(),
        settings = settings, momentum_structure = UniformMomentum(), hartree_treatment = NoHartree())
    field = PLOT._berry_field(problem, nothing)
    @test size(field.matrix) == (5, 7)
    @test abs(sum(field.values)) ≈ 1.0
    other = PLOT._berry_field(problem, nothing;
        band_selection = BHF.Analysis.FixedBandSelection([2]))
    @test sum(field.values) ≈ -sum(other.values)
    both = PLOT._berry_field(problem, nothing;
        band_selection = BHF.Analysis.FixedBandSelection([1, 2]))
    @test all(abs.(both.values) .< 1e-12)
    samples = PLOT._band_samples(problem)
    operator = ITensor(ComplexF64[0 -im; im 0], orbital, orbital')
    colored = PLOT._band_samples(problem; band_color_operator = operator)
    expected_color = [-sin(k[2]) / sqrt(sin(k[1])^2 + sin(k[2])^2 +
        (-1 + cos(k[1]) + cos(k[2]))^2) for (_, k) in get_momentum_gridpoints(grid)]
    @test colored.C[:, 1] ≈ expected_color
    frames = PLOT._berry_frames(problem, nothing, samples, [1])
    gauged = [frame * cis(0.37i) for (i, frame) in enumerate(frames)]
    @test PLOT._berry_flux(frames, (1, 2, 9, 8)) ≈ PLOT._berry_flux(gauged, (1, 2, 9, 8))
    @test isnan(PLOT._berry_flux([zeros(ComplexF64, 2, 1), ones(ComplexF64, 2, 1)], (1, 2)))
end

@testset "Interpolation support" begin
    line = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(2.0, 0.0)]
    itp = PLOT._sample_interpolator(line, [0.0, NaN, 2.0])
    @test isnan(itp(SVector(1.0, 0.0)))
    @test isnan(itp(SVector(0.5, 0.0)))
    @test itp(first(line)) == 0
    singleton = PLOT._sample_interpolator(line, [NaN, 1.0, NaN])
    @test singleton(line[2]) == 1
    @test isnan(singleton(line[1]))
    triangle = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0)]
    interior = PLOT._sample_interpolator(triangle, [0.0, 1.0, 2.0])
    extended = PLOT._sample_interpolator(triangle, [0.0, 1.0, 2.0]; extrapolate = true)
    @test isnan(interior(SVector(1.0, 1.0)))
    @test extended(SVector(1.0, 1.0)) ≈ 1.5
end

@testset "Rendering and solver diagnostics" begin
    for folded in (false, true)
        problem, solver, operator = plotting_problem(:triangular; folded)
        sector_plot = plot_folding_sectors(problem; plot_kwargs = (title = "sectors",))
        @test sector_plot[1][:title] == "sectors"
        @test sum(length(series[:x]) for series in sector_plot.series_list) ==
            get_num_gridpoints(problem.settings.momentum_grid)
        result = BHF.HFResult(ρ_final = bare_hamiltonian(problem), converged = true,
            preloaded = false, n_iter = 3, errors = [0.1, 0.01, 0.001],
            energies = nothing, ρ_trace = nothing,
            order_params = BHF.OrderParameter[BHF.OrderParameters.OperatorOrderParameter(operator, :spin)],
            order_param_trace = reshape(ComplexF64[1 + im, 2 + 2im, 3 + 3im], 1, 3))
        indexed = plot_order_param_trace(result, 1; is_real = false)
        keyed = plot_order_param_trace(result, :spin)
        @test indexed.series_list[1][:y] == [1, 2, 3]
        @test keyed.series_list[1][:y] == [1, 2, 3]
        @test plot_error_trace(result).series_list[1][:y] ≈ result.errors
        # Exercise the rendering backend, not just Plot construction, with
        # varying alpha and missing ragged surface values.
        mktempdir() do directory
            plots = (
                plot_bands_along_grid_slice(problem, solver, TriangularAxis(VertexAxis, 1);
                    unfolded = true, band_nums = [1], band_color_operator = operator),
                plot_3d_band_structure(problem, solver; unfolded = true, interpolation_resolution = 7),
                plot_μ_occupied_states_plane(problem, solver, 0.0; unfolded = true),
                plot_simple_berry_curvature(problem; unfolded = true))
            for (i, plt) in enumerate(plots)
                file = joinpath(directory, "plot_$i.png")
                savefig(plt, file)
                @test filesize(file) > 100
            end
        end
    end
end

@testset "Periodic folded displays and tiny RBZs" begin
    original = test_problem(:fourfold; multi = false)
    grid = construct_parallelogram_grid(original.settings.momentum_grid.domain, (2, 2))
    settings = ProblemSettings(iorbs = original.settings.iorbs, momentum_grid = grid, params = nothing)
    hamiltonian = FullTensor{2}(original.hamiltonian.tensors[1:4])
    solver = SolverSettings(method = BHF.HartreeFock.FetchPreload(), key = :bare_plot)
    for vectors in ((SVector(π, 0.0),), (SVector(π, 0.0), SVector(0.0, π)))
        problem = HFProblem(; hamiltonian, interaction = NoInteraction(),
            settings, momentum_structure = FoldedMomentum(Qs = vectors, truncation_limit = 1),
            hartree_treatment = NoHartree())
        samples = PLOT._band_samples(problem, solver; unfolded = true)
        @test all(isapprox.(vec(sum(samples.W; dims = 2)), 2.0))
        for unfolded in (false, true)
            @test plot_bands_along_grid_slice(problem, solver, 1;
                unfolded, band_nums = [1], interpolation_resolution = 3) isa Plots.Plot
            @test plot_μ_occupied_states_plane(problem, solver, 0.5; unfolded) isa Plots.Plot
            @test plot_simple_berry_curvature(problem, solver; unfolded) isa Plots.Plot
        end
        plt = plot_3d_band_structure(problem; interpolation_resolution = 3)
        @test plt.series_list[1][:seriestype] == :scatter3d
        mktempdir() do directory
            path = joinpath(directory, "tiny_rbz.png")
            savefig(plt, path)
            @test filesize(path) > 100
        end
    end
end

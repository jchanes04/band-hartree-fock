using BandHartreeFock.Plotting, Plots

@testset "Plotting" begin
    problem = chern_problem(; mass=-0.5)
    # Check physical coordinates and values, not every presentation combination.
    bands = plot_bands_along_grid_slice(problem, 1; band_nums=[1],
        plot_kwargs=(title="Occupied band",))
    @test bands isa Plots.Plot
    @test bands[1][:title] == "Occupied band"
    x = sort(unique(k[1] for (_, k) in get_momentum_gridpoints(problem.settings.momentum_grid)))
    @test bands.series_list[1][:x] ≈ x
    @test bands.series_list[1][:y] ≈ [-sqrt(1.25+cos(k)) for k in x]
    @test plot_μ_occupied_states_plane(problem, 0.0) isa Plots.Plot
    @test plot_simple_berry_curvature(problem) isa Plots.Plot
    @test_throws ArgumentError plot_bands_along_grid_slice(problem, 3)

    folded = test_problem(:fourfold; multi=false)
    @test plot_bands_along_grid_slice(folded, 1; unfolded=true) isa Plots.Plot

    # Exercise a triangular grid and the actual headless rendering backend once.
    triangular = test_problem(:ragged; multi=false)
    field = compute_berry_curvature(triangular; unfolded=true)
    @test length(field.values) == length(get_grid_triangles(triangular.settings.momentum_grid))
    @test plot_bands_along_grid_slice(triangular, TriangularAxis(VertexAxis, 1)) isa Plots.Plot
    mktempdir() do directory
        path = joinpath(directory, "bands.png")
        savefig(bands, path)
        @test filesize(path) > 100
    end
end

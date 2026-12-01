@testset "Independent folded and original-grid caches" begin
    for kind in (:fourfold, :ragged), original_first in (false, true)
        problem = test_problem(kind)
        grid = problem.settings.momentum_grid
        filling = 0.37
        temperature = 0.12
        @test problem.cache.noninteracting_bands === nothing
        @test problem.cache.folded_noninteracting_bands === nothing

        # Exercise both orders of the previously conflicting public getters.
        if original_first
            original = get_noninteracting_bands(problem; folded=false)
            @test problem.cache.folded_noninteracting_bands === nothing
            density = get_noninteracting_state(problem; filling_frac=filling, temperature)
        else
            density = get_noninteracting_state(problem; filling_frac=filling, temperature)
            @test problem.cache.noninteracting_bands === nothing
            original = get_noninteracting_bands(problem; folded=false)
        end
        folded = get_noninteracting_bands(problem)
        @test original === problem.cache.noninteracting_bands
        @test folded === problem.cache.folded_noninteracting_bands
        @test original !== folded
        @test get_noninteracting_bands(problem; folded=nothing) === folded
        @test get_noninteracting_bands(problem; folded=true) === folded
        @test get_noninteracting_bands(problem; folded=false) === original
        @test length(original[1]) == get_num_gridpoints(grid)
        @test length(folded[1]) == length(get_folding_indices(problem))
        @test sum(length, original[1]) == sum(length, folded[1])
        @test density isa FullFoldedTensor

        # Compare density matrices across representations, not eigenvector phases.
        original_density = get_noninteracting_state(problem;
            filling_frac=filling, temperature, folded=false)
        @test original_density isa FullTensor
        @test length(original_density.tensors) == get_num_gridpoints(grid)
        @test norm(fold_full_tensor(problem, original_density) - density) < 1e-10
        for folded_flag in (nothing, false, true)
            actual = get_noninteracting_state(problem; filling_frac=filling, temperature, folded=folded_flag)
            expected = folded_flag === false ? original_density : density
            @test norm(actual - expected) < 1e-12
            @test HF._density_trace(actual) ≈ filling * sum(length, original[1]) atol=1e-8
        end
        for folded_flag in (false, true)
            energies, states = get_noninteracting_bands(problem; folded=folded_flag)
            occupations = [n_F.(block, 0.7, temperature) for block in energies]
            expected = construct_density_matrix_tensor(problem, states, occupations; folded=folded_flag)
            actual = get_noninteracting_state(problem; μ0=0.7, temperature, folded=folded_flag)
            @test norm(actual - expected) < 1e-12
        end
        @test get_noninteracting_bands(problem; folded=false) === original
        @test get_noninteracting_bands(problem) === folded

        # Plotting/analysis must deliberately select the original-grid spectrum.
        analysis = BandHartreeFock.Analysis
        @test analysis._band_spectrum(problem; reduced=false) === original
        @test analysis._band_spectrum(problem; reduced=true) === folded
        @test length(analysis._band_data(problem; unfolded=true).energies) == get_num_gridpoints(grid)
        @test length(analysis._band_data(problem).energies) == length(get_folding_indices(problem))
    end
end

@testset "Uniform defaults and invalid folding requests" begin
    problem = test_problem(:uniform)
    bands = get_noninteracting_bands(problem)
    @test get_noninteracting_bands(problem; folded=false) === bands
    @test get_noninteracting_bands(problem; folded=nothing) === bands
    default = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.12)
    explicit = get_noninteracting_state(problem; filling_frac=0.5, temperature=0.12, folded=false)
    @test default isa FullTensor
    @test norm(default-explicit) < 1e-12
    @test_throws ArgumentError get_noninteracting_bands(problem; folded=true)
    @test_throws ArgumentError get_noninteracting_state(problem; filling_frac=0.5, folded=true)
    @test problem.cache.folded_noninteracting_bands === nothing
end

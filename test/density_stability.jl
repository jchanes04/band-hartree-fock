@testset "Clustered spectra retain admissible thermal densities" begin
    rng = MersenneTwister(20261015)
    n = 884 # Comparable to the largest blocks in the reported sweep failure.
    Q = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    levels = repeat([-80.0, -40.0, 40.0, 80.0]; inner=cld(n,4))[1:n] .+ 1e-11randn(rng,n)
    matrix = Q * Diagonal(levels) * Q'
    matrix = (matrix + matrix')/2
    row = Index(n, "clustered orbital")
    band = Index(n, "band")
    block = ITensor(matrix, row, row')
    original = copy(matrix)
    energies, wavefunction = U._diagonalize_operator_block(block, (row,), band)
    vectors = Array(wavefunction, row, band)
    @test issorted(energies)
    @test norm(vectors'vectors-I) < 1e-11
    @test norm(matrix*vectors - vectors*Diagonal(energies))/norm(matrix) < 1e-13
    @test Array(block, row, row') == original

    previous = nothing
    for occupations in (zeros(n), ones(n), n_F.(energies, 0.0, 1.0), n_F.(energies, 0.0, 10.0))
        density = U._density_block(wavefunction, occupations, (row,))
        numeric = Array(density, row, row')
        @test ishermitian(numeric)
        lo, hi = extrema(eigvals(Hermitian(numeric)))
        @test lo >= -5e-12 && hi <= 1+5e-12
        @test isapprox(real(tr(numeric)), sum(occupations); atol=1e-10, rtol=0)
        full = FullTensor{1}([density])
        @test isfinite(HF._density_entropy(full))
        if previous !== nothing
            mixed = HF._convex_density(previous, full, 0.37)
            @test isfinite(HF._density_entropy(mixed))
            @test isapprox(HF._density_trace(mixed),
                0.63HF._density_trace(previous) + 0.37sum(occupations); atol=1e-10, rtol=0)
        end
        previous = full
    end
    @test HF._convex_density(previous, previous, 0.0) === previous
    @test HF._convex_density(previous, previous, 1.0) === previous
end

@testset "Density reconstruction buffer ownership and numeric types" begin
    rng = MersenneTwister(281)
    row, band = Index(4, "orbital"), Index(3, "band")
    for element_type in (Float64, ComplexF64)
        vectors = Matrix(qr(randn(rng, element_type, 4, 4)).Q)[:,1:3]
        wavefunction = ITensor(vectors, row, band)
        buffers = (zeros(ComplexF64,4,3), zeros(ComplexF64,4,4))
        for occupations in ([0.0, 0.4, 1.0], [-0.1, 0.4, 1.0])
            expected = vectors*Diagonal(occupations)*vectors'
            density = U._density_block(wavefunction, occupations, (row,); buffers)
            unbuffered = U._density_block(wavefunction, occupations, (row,))
            snapshot = Array(density, row, row')
            @test snapshot ≈ expected
            @test Array(unbuffered, row, row') ≈ expected
            U._density_block(wavefunction, zeros(3), (row,); buffers)
            @test Array(density, row, row') == snapshot
        end
    end
end

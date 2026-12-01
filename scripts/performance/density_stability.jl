# Standalone numerical check: no package dependencies or sweep inputs required.
# julia --startup-file=no scripts/performance/density_stability.jl
using LinearAlgebra, Random, Printf

mrrr!(job, triangle, matrix) = LinearAlgebra.LAPACK.syevr!(job, 'A', triangle, matrix,
    0.0, 0.0, 0, 0, -1.0)

function gram_density(U, occupations)
    W = U .* reshape(sqrt.(occupations), 1, :)
    density = similar(U, size(U,1), size(U,1))
    BLAS.herk!('U', 'N', 1.0, W, 0.0, density)
    for col in axes(density,2), row in col+1:size(density,1)
        density[row,col] = conj(density[col,row])
    end
    return density
end

function compare_density_eigensolvers(; sizes=(32, 128, 884), repeats=3)
    BLAS.set_num_threads(1)
    rng = MersenneTwister(20261015)
    println("Julia $VERSION, BLAS $(BLAS.get_config()), threads=$(BLAS.get_num_threads())")
    println("n case algorithm eigen_seconds density_seconds orthogonality_F occupation_min occupation_max trace_error")
    # Warm up both LAPACK drivers before measuring.
    for driver in (mrrr!, LinearAlgebra.LAPACK.syevd!)
        driver('V', 'U', Matrix{ComplexF64}(I, 4, 4))
    end
    for n in sizes, clustered in (false, true)
        Q = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
        levels = clustered ? repeat([-80.0, -40.0, 40.0, 80.0]; inner=cld(n,4))[1:n] .+
            1e-11randn(rng, n) : collect(range(-80, 80; length=n))
        H = Q * Diagonal(levels) * Q'
        H = (H + H')/2
        for (label, driver) in (("MRRR", mrrr!),
                                ("D&C", LinearAlgebra.LAPACK.syevd!))
            times = [@elapsed driver('V', 'U', copy(H)) for _ in 1:repeats]
            decomposition = driver('V', 'U', copy(H))
            energies, U = decomposition[1], decomposition[2]
            occupations = @. 1/(exp(energies) + 1)
            reconstruct = label == "MRRR" ?
                () -> (U .* reshape(occupations, 1, :)) * U' : () -> gram_density(U, occupations)
            reconstruct()
            density_times = [@elapsed reconstruct() for _ in 1:repeats]
            density = reconstruct()
            lo, hi = extrema(eigvals(Hermitian((density + density')/2)))
            @printf("%d %s %s %.6f %.6f %.4e %.16g %.16g %.4e\n", n,
                clustered ? "clustered" : "spread", label, minimum(times),
                minimum(density_times), norm(U'U-I), lo, hi, abs(real(tr(density))-sum(occupations)))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_density_eigensolvers()
end

# julia --project=. scripts/performance/diis_benchmark.jl
if !isdefined(@__MODULE__, :HFBenchmarkHelpers)
    include("benchmark_helpers.jl")
end

module DIISBenchmark

using ..HFBenchmarkHelpers
using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using Random, LinearAlgebra, ITensors

# Reproduce the former Pulay overlap computation with full operator products.
function previous_diis_gram(problem::HFProblem, residuals::AbstractVector{<:BandHartreeFock.AbstractFullTensor})
    history_length = length(residuals)
    gram_mat = zeros(ComplexF64, history_length, history_length)
    for col in 1:history_length, row in 1:col
        product = multiply_full_tensors(
            problem.settings, dag_full_tensor(problem.settings, residuals[row]), residuals[col]
        )
        gram_mat[row, col] = trace_full_tensor(problem.settings, product)
        gram_mat[col, row] = conj(gram_mat[row, col])
    end
    return gram_mat
end

# Benchmark Pulay overlaps and the complete thermal-residual DIIS loop.
function run(; layers::Integer = 20, states::Integer = 16, repeats::Integer = 3)
    problem = benchmark_problem(layers, states)
    print_environment("DIIS: three forced updates, six history entries", problem)
    rng = MersenneTwister(319)
    irows = Tuple(values(problem.settings.iorbs))
    row_dims = map(dim, irows)
    block_size = prod(row_dims)
    residuals = [FullTensor{1}([begin
        matrix = randn(rng, ComplexF64, block_size, block_size)
        ITensor(reshape(matrix - matrix', row_dims..., row_dims...), irows..., prime.(irows)...)
    end for _ in problem.hamiltonian.tensors]) for _ in 1:6]
    previous_gram = previous_diis_gram(problem, residuals)
    current_gram = HartreeFock._diis_gram(residuals)
    @assert norm(previous_gram - current_gram)/max(norm(previous_gram), 1.0) < 1e-12

    measure("former operator-product overlaps", () -> previous_diis_gram(problem, residuals); repeats)
    measure("overlaps including packing", () -> HartreeFock._diis_gram(residuals); repeats)
    residual_vectors = [HartreeFock._pack_diis_residual(residual, first(residuals)) for residual in residuals]
    measure("overlaps on cached packed vectors", () -> HartreeFock._diis_gram(residual_vectors); repeats)

    seed = naive_SCF(problem, NaiveSCF(
        filling_frac = 0.5, temperature = 0.03, max_iter = 5, termwise_tol = -1
    ); store_ρs = true, logging = false)
    diis = DIISMethod(
        filling_frac = 0.5, temperature = 0.03, max_iter = 3, termwise_tol = -1,
        preload_history = seed.ρ_trace, history_length = 6
    )
    measure("DIIS, three updates, six history entries", () -> HartreeFock.run_DIIS(problem, diis; logging = false); repeats)
end

end

# Including the script defines its benchmark without running it; tests call it explicitly.
if abspath(PROGRAM_FILE) == @__FILE__
    DIISBenchmark.run()
end

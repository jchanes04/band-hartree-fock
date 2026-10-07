module HFBenchmarkHelpers

using BandHartreeFock, BandHartreeFock.Utils, BandHartreeFock.HartreeFock
using ITensors, LinearAlgebra, Statistics, Printf

export benchmark_problem, measure, reference_fock, print_environment

# Report warmed median runtime, total allocated bytes, and in-sample garbage collection.
function measure(label::AbstractString, operation::Function; repeats::Integer = 3)
    repeats > 0 || throw(ArgumentError("repeats must be positive."))
    operation() # Compile and warm this exact operation before collecting samples.
    samples = map(1:repeats) do _
        GC.gc()
        @timed operation()
    end
    elapsed = median(sample.time for sample in samples)
    allocated = median(sample.bytes for sample in samples)/2.0^20
    gc_time = median(sample.gctime for sample in samples)
    @printf("%-42s %10.3f ms %12.3f MiB %8.3f ms GC\n", label, 1000elapsed, allocated, 1000gc_time)
    return (; elapsed, allocated, gc_time)
end

# Construct a self-contained triangular model with tunable momentum count and orbital size.
function benchmark_problem(layers::Integer = 20, states::Integer = 16)
    layers > 0 || throw(ArgumentError("layers must be positive."))
    states > 0 || throw(ArgumentError("states must be positive."))
    grid = construct_triangular_grid(ContinuumDomain{2}(), layers, 0.05)
    orbital = Index(states, "orb")
    settings = ProblemSettings(iorbs = (orb = orbital,), momentum_grid = grid, params = nothing)
    blocks = [begin
        matrix = Matrix{ComplexF64}(Diagonal([
            0.03orbital_idx + norm(momentum)^2 * (1 + 0.02orbital_idx)
            for orbital_idx in 1:states
        ]))
        for orbital_idx in 1:states-1
            matrix[orbital_idx, orbital_idx+1] = 0.01 + 0.003im * momentum[1]
            matrix[orbital_idx+1, orbital_idx] = conj(matrix[orbital_idx, orbital_idx+1])
        end
        ITensor(matrix, orbital, orbital')
    end for (_, momentum) in get_momentum_gridpoints(grid)]
    interaction = construct_central_interaction(momentum -> 0.1/sqrt(momentum^2 + 0.1), settings)
    return HFProblem(
        hamiltonian = FullTensor{1}(blocks), interaction = interaction,
        hartree_treatment = FullHartree(), momentum_structure = UniformMomentum(), settings = settings
    )
end

# Recompute uniform Fock blocks through allocating dense products as a workspace-independent reference.
function reference_fock(problem::HFProblem, ρ::FullTensor{N}) where N
    orbital = only(values(problem.settings.iorbs))
    num_momenta = length(ρ.tensors)
    block_size = dim(orbital)
    source = Matrix{ComplexF64}(undef, num_momenta, block_size^2)
    for momentum_idx in 1:num_momenta
        source[momentum_idx, :] = vec(Array(ρ.tensors[momentum_idx], orbital, orbital'))
    end
    result = complex.(problem.interaction.values * real.(source), problem.interaction.values * imag.(source)) .* get_momentum_weight(problem.settings.momentum_grid)
    blocks = [ITensor(reshape(copy(result[momentum_idx, :]), block_size, block_size), orbital, orbital')
        for momentum_idx in 1:num_momenta]
    return FullTensor{N}(blocks)
end

# Print the numerical environment and problem dimensions needed to interpret timings.
function print_environment(label::AbstractString, problem::HFProblem)
    println("\n", label)
    println("Julia ", VERSION, "; BLAS ", BLAS.get_config(), "; BLAS threads ", BLAS.get_num_threads())
    println("Julia threads ", Threads.nthreads(), "; CPU ", Sys.CPU_NAME)
    println("Momenta ", get_num_gridpoints(problem.settings.momentum_grid),
        "; states/k ", dim(only(values(problem.settings.iorbs))), "; central interaction; uniform momentum")
end

end

using LinearAlgebra, ITensors, Parameters, StaticArrays
include("problem_defs.jl")

using BandHartreeFock
using BandHartreeFock.Plotting
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters

println("Done compiling!")

function main()
    H0 = construct_hamiltonian(settings)
    println("Hamiltonian constructed!")

    V = create_potential_function(settings)
    interaction = construct_central_interaction(V, settings)

    problem = HFProblem(
        hamiltonian = H0,
        interaction = interaction,
        hartree_treatment = FullHartree(),
        momentum_structure = FoldedMomentum(
            ((@SVector [π/1]),),
            2
        ),
        settings = settings
    )

    # noninteracting_plot = plot_bands_along_grid_slice(problem, 1)
    # display(noninteracting_plot)

    filling_frac = 0.5
    
    # energies, wv = get_noninteracting_bands(problem)

    # momentum_indices = get_momentum_indices(momentum_grid)
    ikr, ifold = get_folding_indices(problem)
    # num_gridpoints = mapreduce(x -> dim(x), *, momentum_indices)
    # num_filled_states = filling_frac * num_gridpoints
    # μ = find_μ(energies, num_filled_states, T=0.001)

    # mixings = map(x -> n_F(x, μ, 0.001), energies)
    # ρ0 = construct_density_matrix_tensor(problem, wv, mixings)
    # add_traceless_hermitian_noise!(ρ0, ikr, ifold, iorb; ε = 1e-2)

    ρ0 = ITensor(ikr, ifold, ifold', iorb, iorb')
    for ikr_val in eachval(ikr)
        ρ0[
            ikr => ikr_val,
            ifold => 1,
            ifold' => 1,
            iorb => 1,
            iorb' => 1
        ] = 0.5
        ρ0[
            ikr => ikr_val,
            ifold => 2,
            ifold' => 2,
            iorb => 1,
            iorb' => 1
        ] = 0.5
        ρ0[
            ikr => ikr_val,
            ifold => 1,
            ifold' => 2,
            iorb => 1,
            iorb' => 1
        ] = 0.01
        ρ0[
            ikr => ikr_val,
            ifold => 2,
            ifold' => 1,
            iorb => 1,
            iorb' => 1
        ] = 0.01
    end

    ss1 = SolverSettings(
        method = NaiveSCF(
            filling_frac = filling_frac,
            max_iter=200,
            mix_frac=0.2,
            termwise_tol=1e-8,
            ρ0 = ρ0
        ),
        key = :method1
    )

    ρ = get_interacting_state(problem, ss1)

    # @show ρ

    Φ = 0.0
    for ikr_val in eachval(ikr)
        Φ += ρ[
            ikr => ikr_val,
            iorb => 1,
            iorb' => 1,
            ifold => 1,
            ifold' => 2
        ] / dim(ikr)
    end

    @show Φ

    # interacting_plot = plot_bands_along_grid_slice(problem, ss1)
    # display(interacting_plot)

    # ρ = get_interacting_state(problem, ss1)

    # Δ = construct_scalar_order_parameter()
end

using ITensors
using LinearAlgebra
using Random

function add_traceless_hermitian_noise!(
    ρ::ITensor,
    ikr::Index,
    ifold::Index,
    iorb::Index;
    ε::Float64 = 1e-4
)

    # Combined indices for matrix representation
    row_comb = combiner(ifold, iorb)
    col_comb = combiner(ifold', iorb')

    irow = uniqueind(row_comb, (ifold, iorb))
    icol = uniqueind(col_comb, (ifold', iorb'))

    for ikr_val in eachval(ikr)
        # Generate random Hermitian matrix
        X = randn(
            ComplexF64,
            dim(ifold) * dim(iorb), dim(ifold) * dim(iorb)
        )
        δ = (X + X') / 2

        # Convert noise to ITensor
        noise = ITensor(ε * δ, irow, icol)
        ρ .+= noise * row_comb * col_comb * onehot(ikr => ikr_val)
    end

    kr_traces = [
        real(tr(Array(
            ρ * row_comb * col_comb * onehot(ikr => ikr_val),
            irow, icol
        )))
        for ikr_val in eachval(ikr)
    ]
    total_trace = sum(kr_traces)
    correction = total_trace / (dim(ikr) * dim(ifold) * dim(iorb))
    ones_kr = fill!(ITensor(ComplexF64, ikr), 1.0)
    ρ .-= correction * ones_kr * delta(iorb, iorb') * delta(ifold, ifold')

    return nothing
end

main()
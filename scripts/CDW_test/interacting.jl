using LinearAlgebra, SpecialFunctions, ProgressMeter, JLD2, ITensors, SparseArrays, Parameters
include("problem_defs.jl")

using BandHartreeFock
using BandHartreeFock.Plotting
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters

println("Done compiling!")

function main()
    H0 = constructHamiltonian(settings)
    println("Hamiltonian constructed!")

    V = create_potential_function(settings)
    interaction = construct_central_interaction(V, settings)

    problem = HFProblem(
        hamiltonian = H0,
        interaction = interaction,
        hartree_treatment = FullHartree(),
        momentum_structure = FoldedMomentum(
            ((π/1, 0.0, 0.0),),
            2
        ),
        settings = settings
    )

    noninteracting_plot = plot_bands_along_kaxis(problem, ikx, Dict(iky=>1, ikz=>1))
    display(noninteracting_plot)

    filling_frac = 0.5
    
    ss1 = SolverSettings(
        method = NaiveSCF(
            filling_frac = filling_frac,
            max_iter=2,
            mix_frac=0.2,
            termwise_tol=1e-20
        ),
        key = :method1
    )

    interacting_plot = plot_bands_along_kaxis(problem, ss1, ikx, Dict(iky=>1, ikz=>1))
    # display(interacting_plot)

    # ρ = get_interacting_state(problem, ss1)

    # Δ = construct_scalar_order_parameter()
end

main()
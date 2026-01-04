using LinearAlgebra, SpecialFunctions, ProgressMeter, JLD2, ITensors, SparseArrays, Parameters
include("../src/BandHartreeFock.jl")
include("problemDefs.jl")

using .BandHartreeFock
using .BandHartreeFock.Plotting
using .BandHartreeFock.Utils
using .BandHartreeFock.HartreeFock

println("Done compiling!")

function main()
    H0 = constructHamiltonian(settings)
    println("Hamiltonian constructed!")

    interaction = construct_central_potential(V, settings)

    problem = HFProblem(
        hamiltonian = H0,
        interaction = interaction,
        settings = settings
    )

    # noninteracting_plot = plot_bands_along_kaxis(problem, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1))
    noninteracting_plot = plot_filled_states_plane(problem, ikz=>1, 0.5 + 1/(N_orb*N_SL); band_num=Int64(N_orb*N_SL//2+3))
    display(noninteracting_plot)

    filling_frac = 0.48
    
    ss1 = SolverSettings(
        method = NaiveSCF(
            filling_frac = filling_frac,
            max_iter=100,
            mix_frac=0.2
        ),
        key = :method1
    )

    # interacting_plot = plot_bands_along_kaxis(problem, ss1, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1))
    interacting_plot = plot_filled_states_plane(problem, ss1, ikz=>1, 0.5 + 1/(N_orb*N_SL); band_num=Int64(N_orb*N_SL//2+3))
    display(interacting_plot)
end

main()
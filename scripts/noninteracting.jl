using LinearAlgebra, SpecialFunctions, ProgressMeter, JLD2, ITensors, SparseArrays, Parameters
# include("../src/BandHartreeFock.jl")
include("problemDefs.jl")

using BandHartreeFock
using BandHartreeFock.Plotting

println("Done compiling!")

H = constructHamiltonian(settings)
println("Constructed H!")

problem = HFProblem(
    hamiltonian = H,
    interaction = NoPotential(),
    hartree_treatment = NoHartree(),
    settings = settings
)

k_slice = [(2, iky_val, 1) for iky_val in eachval(iky)]
plot_bands_along_kaxis(problem, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1))

# plot_filled_states_plane(problem, ikz=>1, 0.5 + 1/(N_orb*N_SL); band_num=Int64(N_orb*N_SL//2+3))

# plot_μ_occupied_states_plane(problem, ikz=>1, -50; band_num=Int64(N_orb*N_SL//2))
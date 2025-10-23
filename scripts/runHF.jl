using LinearAlgebra, SpecialFunctions, ProgressMeter, JLD2, ITensors, SparseArrays, Parameters
using Base: @views
include("../src/BandHartreeFock.jl")
include("problemDefs.jl")

println("Done compiling!")

# Create grids in momentum space
N_kx, N_ky, N_kz = 21, 21, 1
kx_rad, ky_rad, kz_rad = 0.2, 0.2, π/100
kx_grid = range(-kx_rad, kx_rad, length=N_kx)
ky_grid = range(-ky_rad, ky_rad, length=N_ky)
# kz_grid = range(-kz_rad, kz_rad, length=N_kz)
kz_grid = [0]

# This problem has 4 orbitals in each layer
N_orb = 4
# Number of septuple-layers simualated
N_SL = 3

ikx = Index(N_kx, "kx")
iky = Index(N_ky, "ky")
ikz = Index(N_kz, "kz")

iorb = Index(N_orb, "orb")
iSL = Index(N_SL, "SL")

params = HamiltonianParams(
    ikx=ikx,
    iky=iky,
    ikz=ikz,
    iorb=iorb,
    iSL=iSL,

    kx_grid=kx_grid,
    ky_grid=ky_grid,
    kz_grid=kz_grid,

    γ0 = -10.0,
    # a0 = 4.32, # in-plane lattice constant in A
    c0 = 0.7, # out of plane lattice const in nm
    # d = 0.3, # separation between two SLs in nm
    ulist = [0.0 for i in 0:2*N_SL],
    γ = 17000/4.32^2,
    m0 = 40.0,
    β0 = 9400/4.32^2,
    β1 = 8000000/4.32^3,
    α = 3200/4.32,
    t1 = -53.0,
    t2 = 46.3,
    λ = 55.7,
    α3 = 10.0/4.32^2,
    m1 = 50.0,
    m2 = 90.0,
    γaf = 0.5
)

H0 = constructHamiltonian(params)
println("Hamiltonian constructed!")

noninteracting_plot = plot_bands_along_kaxis(H0, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1), params)
display(noninteracting_plot)

energies, wv = get_eigen_tensors(H0, params)

filling_frac = 0.49
num_filled_states = filling_frac * dim(ikx) * dim(iky) * dim(ikz) * dim(iorb) * dim(iSL)
μ = find_μ(energies, num_filled_states, T=0.1)
println("μ found: $μ")

mixings = map(x -> n_F(x, μ, 0.1), energies)
ρ0 = construct_density_matrix_tensor(wv, mixings, params)

F_tens = central_potential_fock_tensor(V, ρ0, params)
println("constructed initial F tensor")

F_test = F_tens * onehot(ikx => 1) * onehot(iky => 1) * onehot(ikz => 1)

ρ_final = naive_SCF(ρ0, H0, V, filling_frac, params, max_iter=80, mix_frac=0.9)
F_final = central_potential_fock_tensor(V, ρ_final, params)

println("constructed final F tensor")

# E_final, wv_final = get_eigen_tensors(H0 - F_final, params)
final_plot1 = plot_bands_along_kaxis(H0 - F_final, iky, Dict(ikx=>Int64((N_kx + 1) // 2), ikz=>1), params)
display(final_plot1)

final_plot2 = plot_bands_along_kaxis(H0 - F_final, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1), params)
display(final_plot2)

final_plot3 = plot_filled_states_plane(H0 - F_final, ikz=>1, 0.5 + 1/(N_orb*N_SL), dim(iorb) * dim(iSL), params, band_num=Int64(N_orb*N_SL//2+2))
display(final_plot3)

final_plot4 = plot_filled_states_plane(H0 - F_final, ikz=>1, 0.5 + 1/(N_orb*N_SL), dim(iorb) * dim(iSL), params, band_num=Int64(N_orb*N_SL//2+1))
display(final_plot4)

final_plot5 = plot_filled_states_plane(H0 - F_final, ikz=>1, 0.5 + 1/(N_orb*N_SL), dim(iorb) * dim(iSL), params, band_num=Int64(N_orb*N_SL//2))
display(final_plot5)

final_plot6 = plot_filled_states_plane(H0 - F_final, ikz=>1, 0.5 + 1/(N_orb*N_SL), dim(iorb) * dim(iSL), params, band_num=Int64(N_orb*N_SL//2-1))
display(final_plot6)
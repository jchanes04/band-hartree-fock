using LinearAlgebra, SpecialFunctions, ProgressMeter, JLD2, ITensors, SparseArrays, Parameters
include("../src/BandHartreeFock.jl")
include("problemDefs.jl")

println("Done compiling!")

# Create grids in momentum space
N_kx, N_ky, N_kz = 25, 25, 1
kx_rad, ky_rad, kz_rad = 0.2, 0.2, π/100
kx_grid = range(-kx_rad, kx_rad, length=N_kx)
ky_grid = range(-ky_rad, ky_rad, length=N_ky)
# kz_grid = range(-kz_rad, kz_rad, length=N_kz)
kz_grid = [0]

# This problem has 4 orbitals in each layer
N_orb = 4
# Number of septuple-layers simualated
N_SL = 4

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

H = constructHamiltonian(params)

println("Constructed H!")

# H_test = H * onehot(ikx => 13) * onehot(iky => 1) * onehot(ikz => 1) * onehot()
# @show H_test

# k_slice = [(2, i, 1) for i in 1:N_ky]
# plot_bands_along_kaxis(H, ikx, Dict(iky=>Int64((N_ky + 1) // 2), ikz=>1), params)

plot_filled_states_plane(H, ikz=>1, 0.5 + 1/(N_orb*N_SL), dim(iorb) * dim(iSL), params, band_num=Int64(N_orb*N_SL//2+3))

# plot_μ_occupied_states_plane(H, ikz=>1, -50, params, band_num=Int64(N_orb*N_SL//2))
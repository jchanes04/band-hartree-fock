using ITensors, BandHartreeFock, Parameters

using BandHartreeFock.Utils

# Create grids in momentum space
N_kx, N_ky, N_kz = 8, 1, 1
kx_rad, ky_rad, kz_rad = π/1, 0.0, 0.0
momentum_grid = construct_rectangular_grid((N_kx, N_ky, N_kz), kx_rad, ky_rad, kz_rad)

# No spin index, so only one state per k
N_orb = 1

ikx = Index(N_kx, "kx")
iky = Index(N_ky, "ky")
ikz = Index(N_kz, "kz")

iorb = Index(N_orb, "orb")

@with_kw struct HamiltonianParams
    t::Float64
    V0::Float64
end

params = HamiltonianParams(
    t = 1.0,
    V0 = 1.0
)

settings = ProblemSettings(
    ikx=ikx,
    iky=iky,
    ikz=ikz,
    iorbs=(iorb=iorb,),

    momentum_grid=momentum_grid,
    reciprocal_basis=(
        (2 * π, 0, 0),
        (0, 1, 0),
        (0, 0, 1)
    ),

    params=params
)

function constructHamiltonian(settings::ProblemSettings)
    @unpack ikx, iky, ikz, iorbs, momentum_grid, params = settings
    iorb, = iorbs
    @unpack t, = params

    result = ITensor(ComplexF64, ikx, iky, ikz, iorb, iorb')
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val = ik_vals[1]
        kx = k[1]
        result += -2 * t * cos(kx) *
            onehot(ikx => ikx_val) *
            onehot(iky => 1) *
            onehot(ikz => 1) *
            onehot(iorb => 1) *
            onehot(iorb' => 1)
    end

    return result
end

function create_potential_function(settings::ProblemSettings)
    @unpack params, = settings
    @unpack V0, = params

    return q -> 2 * V0 * cos(q)
end

function construct_Δ_tensor(settings::ProblemSettings)
    @unpack ikx, iky, ikz, iorbs = settings
    iorb, = iorbs

    result = ITensor(ikx, iky, ikz, iorb, iorb')
    for ikx_val in eachval(ikx)
        result[
            ikx => ikx_val
        ]
    end
end
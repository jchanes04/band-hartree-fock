using ITensors, BandHartreeFock, Parameters

using BandHartreeFock.Utils

# Create grids in momentum space
momentum_domain = LatticeBZ((
    (@SVector [2π]),
))
momentum_grid = construct_parallelogram_grid(
    momentum_domain,
    (50,);
)

# No spin index, so only one state per k
N_orb = 1
iorb = Index(N_orb, "orb")

@with_kw struct HamiltonianParams
    t::Float64
    V0::Float64
end

params = HamiltonianParams(
    t = 1.0,
    V0 = 12.0
)

settings = ProblemSettings(
    iorbs=(iorb=iorb,),

    momentum_grid=momentum_grid,

    params=params
)

function construct_hamiltonian(settings::ProblemSettings)
    @unpack iorbs, momentum_grid, params = settings
    iorb, = iorbs
    @unpack t, = params

    ikx, = get_momentum_indices(momentum_grid)

    result = ITensor(ComplexF64, ikx, iorb, iorb')
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val = ik_vals[1]
        kx = k[1]

        result[
            ikx => ikx_val,
            iorb => 1,
            iorb' => 1
        ] = -2 * t * cos(kx)
    end

    return result
end

function create_potential_function(settings::ProblemSettings)
    @unpack momentum_grid, params = settings
    @unpack V0, = params
    momentum_indices = get_momentum_indices(momentum_grid)
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    return q -> 2 * V0 * cos(q) / num_gridpoints
end

function construct_Δ_tensor(settings::ProblemSettings)
    @unpack momentum_grid, iorbs = settings
    iorb, = iorbs

    ikx, = get_momentum_indices(momentum_grid)

    result = ITensor(ikx, iorb, iorb')
    for ikx_val in eachval(ikx)
        result[
            ikx => ikx_val
        ]
    end

    return result
end
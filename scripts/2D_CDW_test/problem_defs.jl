using LinearAlgebra, ITensors, Parameters, StaticArrays

using BandHartreeFock
using BandHartreeFock.Utils

@with_kw struct HamiltonianParams
    t::Float64
    V0::Float64
end

@with_kw struct CDWProblemSetupData
    num_k_points::Tuple{Int, Int}
    params::HamiltonianParams
end

@with_kw struct CDWProblemDetails
    momentum_domain::LatticeBZ
    momentum_grid::BandHartreeFock.MomentumGrid
    iorb::Index
    settings::ProblemSettings
    hamiltonian::ITensor
end

function initialize_problem(setup_data::CDWProblemSetupData)
    @unpack num_k_points, params = setup_data

    momentum_domain = LatticeBZ((
        (@SVector [2π, 0]),
        (@SVector [0, 2π])
    ))

    momentum_grid = construct_parallelogram_grid(
        momentum_domain,
        num_k_points
    )

    iorb = Index(1, "orb")

    settings = ProblemSettings(
        iorbs=(iorb=iorb,),
        momentum_grid=momentum_grid,
        params=params
    )

    hamiltonian = construct_hamiltonian(settings)

    details = CDWProblemDetails(
        momentum_domain=momentum_domain,
        momentum_grid=momentum_grid,
        iorb=iorb,
        settings=settings,
        hamiltonian=hamiltonian
    )

    return details
end

function construct_hamiltonian(settings::ProblemSettings)
    @unpack iorbs, momentum_grid, params = settings
    iorb, = iorbs
    @unpack t, = params

    ikx, iky = get_momentum_indices(momentum_grid)

    result = ITensor(ComplexF64, ikx, iky, iorb, iorb')
    for (ik_vals, k) in get_momentum_gridpoints(momentum_grid)
        ikx_val, iky_val = ik_vals
        kx, ky = k

        result[
            ikx => ikx_val,
            iky => iky_val,
            iorb => 1,
            iorb' => 1
        ] = -2 * t * (cos(kx) + cos(ky))
    end

    return result
end

function create_potential_function(settings::ProblemSettings)
    @unpack momentum_grid, params = settings
    @unpack V0, = params
    momentum_indices = get_momentum_indices(momentum_grid)
    num_gridpoints = mapreduce(dim, *, momentum_indices)

    return q -> 2 * V0 * (cos(q[1]) + cos(q[2])) / num_gridpoints
end

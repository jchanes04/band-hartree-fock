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

    hamiltonian = build_full_tensor(momentum_grid) do (k, _)
        hamiltonian_block(k, settings)
    end

    details = CDWProblemDetails(
        momentum_domain=momentum_domain,
        momentum_grid=momentum_grid,
        iorb=iorb,
        settings=settings,
        hamiltonian=hamiltonian
    )

    return details
end

function hamiltonian_block(k, settings)
    @unpack iorbs, params = settings
    iorb, = iorbs
    @unpack t, = params

    kx, ky = k

    block = ITensor(ComplexF64, iorb, iorb')
    block[
        iorb => 1,
        iorb' => 1
    ] = -2 * t * (cos(kx) + cos(ky))

    return block
end

function create_potential_function(settings::ProblemSettings)
    @unpack momentum_grid, params = settings
    @unpack V0, = params
    num_gridpoints = get_num_gridpoints(momentum_grid)

    return q -> 2 * V0 * (cos(q[1]) + cos(q[2])) / num_gridpoints
end

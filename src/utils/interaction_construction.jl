using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: MomentumConservingInteraction, CentralInteraction, AbstractInteraction

function construct_central_interaction(
    ft_potential::Function,
    settings::ProblemSettings
)
    @unpack momentum_grid, = settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    grid_dims = map(dim, momentum_indices)

    A_array = [
        let
            wrapped = momentum_grid.domain isa LatticeBZ ?
                wrap_to_BZ(k .- kp, momentum_grid.domain) :
                k .- kp
            ft_potential(norm(wrapped))
        end
        for (_, k) in get_momentum_gridpoints(momentum_grid),
            (_, kp) in get_momentum_gridpoints(momentum_grid)
    ]

    momentum_transfer_tensor = ITensor(
        reshape(
            A_array,
            grid_dims...,
            grid_dims...
        ),
        momentum_indices...,
        momentum_indices_p...
    )

    return CentralInteraction(
        ft_potential,
        momentum_transfer_tensor
    )
end

function construct_momentum_conserving_interaction(
    ft_potential::Function,
    settings::ProblemSettings
)
    @unpack momentum_grid, = settings
    momentum_indices = get_momentum_indices(momentum_grid)
    momentum_indices_p = map(prime, momentum_indices)
    grid_dims = map(dim, momentum_indices)

    A_array = [
        let
            wrapped = momentum_grid.domain isa LatticeBZ ?
                wrap_to_BZ(k .- kp, momentum_grid.domain) :
                k .- kp
            ft_potential(wrapped)
        end
        for (_, k) in get_momentum_gridpoints(momentum_grid),
            (_, kp) in get_momentum_gridpoints(momentum_grid)
    ]

    momentum_transfer_tensor = ITensor(
        reshape(
            A_array,
            grid_dims...,
            grid_dims...
        ),
        momentum_indices...,
        momentum_indices_p...
    )

    return CentralInteraction(
        ft_potential,
        momentum_transfer_tensor
    )
end
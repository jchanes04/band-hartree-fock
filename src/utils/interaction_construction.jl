using ITensors, Parameters
using ..BandHartreeFock
using ..BandHartreeFock: MomentumConservingInteraction, CentralInteraction, AbstractInteraction

# Store the supplied Fourier potential unchanged; kernels apply the grid weight.
# Scalar interactions are shared by all orbitals and must be real and even in q.
function construct_momentum_interaction_matrix(
    potential,
    momentum_grid,
    radial::Bool
)
    k_points = [
        k
        for (_, k) in get_momentum_gridpoints(momentum_grid)
    ]

    return [
        let
            q = k - kp
            wrapped_q = momentum_grid.domain isa LatticeBZ ?
                wrap_to_BZ(q, momentum_grid.domain) :
                q

            radial ?
                potential(norm(wrapped_q)) :
                potential(wrapped_q)
        end
        for k in k_points, kp in k_points
    ]
end

function construct_central_interaction(
    ft_potential::F,
    settings::ProblemSettings
) where {F}
    @unpack momentum_grid = settings

    interaction_matrix = construct_momentum_interaction_matrix(
        ft_potential,
        momentum_grid,
        true
    )

    return CentralInteraction(
        ft_potential,
        interaction_matrix
    )
end

# Construct a momentum-conserving interaction from a callable Fourier potential.
function construct_momentum_conserving_interaction(
    ft_potential::F,
    settings::ProblemSettings{D}
) where {F,D}
    @unpack momentum_grid = settings

    interaction_matrix = construct_momentum_interaction_matrix(
        ft_potential,
        momentum_grid,
        false
    )

    return MomentumConservingInteraction{D}(
        ft_potential,
        interaction_matrix
    )
end

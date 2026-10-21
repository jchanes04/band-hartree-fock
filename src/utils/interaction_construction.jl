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
    settings::ProblemSettings;
    orbital_indices::Tuple{Vararg{Symbol}} = ()
) where {F}
    isempty(orbital_indices) || return _construct_orbital_interaction(ft_potential, settings, true, orbital_indices)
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
    settings::ProblemSettings{D};
    orbital_indices::Tuple{Vararg{Symbol}} = ()
) where {F,D}
    isempty(orbital_indices) || return _construct_orbital_interaction(ft_potential, settings, false, orbital_indices)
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

# Precompute only the selected state pairs; q geometry and callback dispatch are
# outside every solver iteration. NamedTuple states keep multi-index callbacks clear.
function _construct_orbital_interaction(potential, settings, radial, names)
    length(unique(names)) == length(names) || throw(ArgumentError("orbital_indices must be unique."))
    all(name -> haskey(settings.iorbs, name), names) ||
        throw(ArgumentError("orbital_indices must name indices in settings.iorbs."))
    selected = NamedTuple{names}(map(name -> settings.iorbs[name], names))
    states = _orbital_states(selected)
    points = [k for (_, k) in get_momentum_gridpoints(settings.momentum_grid)]
    nk, na = length(points), length(states)
    table = Array{Float64}(undef, nk, nk, na, na)
    arguments = _orbital_momentum_arguments(points, settings.momentum_grid.domain, Val(radial))
    _fill_orbital_table!(table,potential,arguments,states)
    _validate_orbital_table(table)
    return OrbitalInteraction(potential, selected, table)
end

function _validate_orbital_table(table::Array{Float64,4})
    # Separate evenness and state symmetry are needed for Hermitian exchange and
    # a self-adjoint HF response, including at wrapped Brillouin-zone boundaries.
    nk,na = size(table,1),size(table,3)
    for b in 1:na, a in 1:na, kp in 1:nk, k in 1:nk
        value = table[k,kp,a,b]
        isapprox(value, table[kp,k,a,b]; atol=1e-12, rtol=1e-10) &&
        isapprox(value, table[k,kp,b,a]; atol=1e-12, rtol=1e-10) ||
            throw(ArgumentError("Orbital potentials must be even in q and symmetric in their two orbital states."))
    end
    return nothing
end

# Keep selected names in the type domain so collecting states produces a
# concrete element type, avoiding boxed callback arguments for every (k,kp,a,b).
function _orbital_states(indices::NamedTuple{Names}) where Names
    return vec([NamedTuple{Names}(Tuple(state))
        for state in CartesianIndices(map(dim,values(indices)))])
end

_orbital_transfer_argument(q, ::Val{true}) = norm(q)
_orbital_transfer_argument(q, ::Val{false}) = q

function _orbital_momentum_arguments(points, domain, radial::Val)
    return [let q = k-kp
        wrapped = domain isa LatticeBZ ? wrap_to_BZ(q,domain) : q
        _orbital_transfer_argument(wrapped,radial)
    end for k in points, kp in points]
end

# Function barrier specializes on the concrete NamedTuple state and q types,
# even when the selected names were assembled dynamically by the caller.
function _fill_orbital_table!(table,potential,arguments,states)
    nk,na = size(table,1),length(states)
    for b in 1:na, a in 1:na, kp in 1:nk, k in 1:nk
        value = potential(arguments[k,kp],states[a],states[b])
        value isa Real && isfinite(value) || throw(ArgumentError("Orbital potentials must return finite real values."))
        table[k,kp,a,b] = value
    end
    return nothing
end

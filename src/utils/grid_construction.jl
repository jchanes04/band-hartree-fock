using StaticArrays
using ..BandHartreeFock
using ..BandHartreeFock: MomentumDomain, ContinuumDomain

# Use a triangular mesh for C3 symmetry; square meshes can bias nematic order.
function construct_parallelogram_grid(
    domain::MD, num_points::NTuple{D, Int};
    k_rads::Union{NTuple{D, Float64}, Nothing} = nothing,
    grid_basis::Union{NTuple{D, SVector{D, Float64}}, Nothing} = nothing
) where {D, MD <: MomentumDomain}

    if domain isa ContinuumDomain && grid_basis === nothing
        throw(ErrorException(
            "Continuum domain parallelogram grids require a grid basis since the Brillouin zone is not defined"
        ))
    end

    # If grid basis is defined, use that.
    # If no grid basis is defined and the problem is lattice,
    # use multiples of the reciprocal basis.
    #
    # By default, span the full BZ. If k_rads is supplied,
    # rescale the grid basis to the requested momentum radii.
    if grid_basis === nothing
        if domain isa LatticeBZ && k_rads === nothing
            new_grid_basis = map(
                x -> x[1] ./ x[2],
                zip(domain.reciprocal_basis, num_points)
            )
        elseif domain isa LatticeBZ
            normalized_reciprocal_basis = map(
                x -> x ./ norm(x),
                domain.reciprocal_basis
            )

            new_grid_basis = map(
                x -> 2 .* x[1] .* x[2] ./ (x[3] - 1),
                zip(normalized_reciprocal_basis, k_rads, num_points)
            )
        end
    elseif k_rads === nothing
        new_grid_basis = grid_basis
    else
        normalized_grid_basis = map(
            x -> x ./ norm(x),
            grid_basis
        )

        new_grid_basis = map(
            x -> 2 .* x[1] .* x[2] ./ (x[3] - 1),
            zip(normalized_grid_basis, k_rads, num_points)
        )
    end

    npts = prod(num_points)

    index_points = Vector{NTuple{D, Int}}(undef, npts)
    k_points = Vector{SVector{D, Float64}}(undef, npts)

    for (idx, p) in enumerate(
        Iterators.product((1:N for N in num_points)...)
    )
        index_points[idx] = p

        k_points[idx] = SVector{D, Float64}(
            mapreduce(
                x -> (x[1] - (x[2] + 1) / 2) .* x[3],
                +,
                zip(p, num_points, new_grid_basis)
            )
        )
    end

    wrap_edges = k_rads === nothing && domain isa LatticeBZ

    return ParallelogramGrid(
        domain,
        k_points,
        index_points,
        wrap_edges,
        Tuple(new_grid_basis)
    )
end

function rotate_point(k, angle)
    c, s = cos(angle), sin(angle)
    return @SVector [
        c * k[1] - s * k[2],
        s * k[1] + c * k[2]
    ]
end

# Hexagonal shells preserve C6/C3; each momentum cell has area sqrt(3)/2*k_spacing^2.
function construct_triangular_grid(
    domain::MD, num_layers::Int, k_spacing::Float64;
    offset_angle::Real = 0.0
) where {MD <: MomentumDomain}

    num_gridpoints = 1 + 3 * num_layers * (num_layers + 1)

    base_k_points = Vector{SVector{2, Float64}}(undef, num_gridpoints)
    base_k_points[1] = SVector{2, Float64}(0.0, 0.0)

    # Points wrap counterclockwise with increasing side_point_num.
    point_idx = 2

    for layer_length in 1:num_layers
        for side_point_num in 1:layer_length
            n = side_point_num - 1

            base_k_points[point_idx] = SVector{2, Float64}(
                layer_length * k_spacing - 0.5 * k_spacing * n,
                sqrt(3) / 2 * k_spacing * n
            )

            base_k_points[point_idx + 1] = SVector{2, Float64}(
                0.5 * layer_length * k_spacing - k_spacing * n,
                sqrt(3) / 2 * layer_length * k_spacing
            )

            base_k_points[point_idx + 2] = SVector{2, Float64}(
                -0.5 * layer_length * k_spacing - 0.5 * k_spacing * n,
                sqrt(3) / 2 * layer_length * k_spacing -
                    sqrt(3) / 2 * k_spacing * n
            )

            base_k_points[point_idx + 3] = SVector{2, Float64}(
                -layer_length * k_spacing + 0.5 * k_spacing * n,
                -sqrt(3) / 2 * k_spacing * n
            )

            base_k_points[point_idx + 4] = SVector{2, Float64}(
                -0.5 * layer_length * k_spacing + k_spacing * n,
                -sqrt(3) / 2 * layer_length * k_spacing
            )

            base_k_points[point_idx + 5] = SVector{2, Float64}(
                0.5 * layer_length * k_spacing + 0.5 * k_spacing * n,
                -sqrt(3) / 2 * layer_length * k_spacing +
                    sqrt(3) / 2 * k_spacing * n
            )

            point_idx += 6
        end
    end

    k_points = rotate_point.(base_k_points, offset_angle)

    return TriangularGrid(
        domain,
        num_layers,
        offset_angle,
        k_spacing,
        k_points
    )
end

function construct_cutoff_grid(domain::MD, dimension::Int, cutoff::Float64, num_points::Int) where {MD <: ContinuumDomain}    
    k_points = Vector{SVector{D,Float64}}(undef, num_points)

    throw(ErrorException("Not implemented yet"))

    if dimension == 1

    elseif dimension == 2

    elseif dimension == 3

    else
        throw(ErrorException("Grid construction only defined for 1, 2, or 3 dimensions"))
    end

    return CutoffGrid(domain, cutoff, index, k_points)
end

function construct_folded_structure(Q_vectors::NTuple{N, Tuple{Float64, Float64, Float64}}) where N
    return FoldedMomentum(
        Q_vectors
    )
end
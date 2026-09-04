using StaticArrays
using ..BandHartreeFock
using ..BandHartreeFock: MomentumDomain, ContinuumDomain

# Convert triangular-grid index -> axial hex coordinates
function triangular_index_to_axial(idx::Int)
    idx == 1 && return (0, 0)

    ring = 1
    start = 2
    while idx >= start + 6ring
        start += 6ring
        ring += 1
    end

    offset = idx - start
    t = offset ÷ 6          # distance CCW from a corner
    side = offset % 6       # which corner/side

    corners = (
        ( ring,      0),
        (      0, ring),
        (-ring, ring),
        (-ring,     0),
        (     0,-ring),
        ( ring,-ring),
    )

    ccw_steps = (
        (-1,  1),
        (-1,  0),
        ( 0, -1),
        ( 1, -1),
        ( 1,  0),
        ( 0,  1),
    )

    q, r = corners[side + 1]
    dq, dr = ccw_steps[side + 1]

    return (q + t*dq, r + t*dr)
end


# Convert axial hex coordinates -> triangular-grid index
function axial_to_triangular_index(q::Int, r::Int)
    ring = max(abs(q), abs(r), abs(q + r))

    ring == 0 && return 1

    corners = (
        ( ring,      0),
        (      0, ring),
        (-ring, ring),
        (-ring,     0),
        (     0,-ring),
        ( ring,-ring),
    )

    ccw_steps = (
        (-1,  1),
        (-1,  0),
        ( 0, -1),
        ( 1, -1),
        ( 1,  0),
        ( 0,  1),
    )

    start = 2 + 3*(ring - 1)*ring

    for side in 0:5
        cq, cr = corners[side + 1]
        dq, dr = ccw_steps[side + 1]

        if dq != 0
            t = (q - cq) ÷ dq
        else
            t = (r - cr) ÷ dr
        end

        if 0 <= t < ring &&
           q == cq + t*dq &&
           r == cr + t*dr
            return start + 6t + side
        end
    end

    error("Invalid axial coordinate ($q,$r)")
end


function get_triangular_neighbor_indices(momentum_grid::TriangularGrid, ik_val::Int)
    q, r = triangular_index_to_axial(ik_val)

    # Counterclockwise starting from the rightmost neighbor
    neighbor_dirs = (
        ( 1,  0),  # east
        ( 0,  1),  # northeast
        (-1,  1),  # northwest
        (-1,  0),  # west
        ( 0, -1),  # southwest
        ( 1, -1),  # southeast
    )

    result = ntuple(i -> begin
        dq, dr = neighbor_dirs[i]
        idx = axial_to_triangular_index(q + dq, r + dr)
        idx <= length(momentum_grid.grid_k_points) ? idx : -1
    end, 6)

    return result
end

function get_grid_triangles(momentum_grid::TriangularGrid)
    triangles = NTuple{3,Int}[]

    for ik in 1:length(momentum_grid.grid_k_points)
        neighbors = get_triangular_neighbor_indices(momentum_grid, ik)

        for j in 1:6
            n1 = neighbors[j]
            n2 = neighbors[mod1(j + 1, 6)]

            if n1 != -1 && n2 != -1 && ik < n1 && ik < n2
                push!(triangles, (ik, n1, n2))
            end
        end
    end

    return triangles
end

function interpolate_triangular_grid(
    momentum_grid::TriangularGrid,
    values::AbstractVector,
    target::SVector{2,<:Real},
)
    points = momentum_grid.grid_k_points

    # Actual Cartesian embedding of the axial coordinates.
    i00 = axial_to_triangular_index(0, 0)
    i10 = axial_to_triangular_index(1, 0)
    i01 = axial_to_triangular_index(0, 1)

    origin = points[i00]
    a1 = points[i10] - origin
    a2 = points[i01] - origin

    # Cartesian -> axial.
    # SMatrix uses column-major ordering
    A = SMatrix{2,2,Float64}(
        a1[1], a1[2],
        a2[1], a2[2],
    )

    q̃, r̃ = A \ (target - origin)

    q = floor(Int, q̃)
    r = floor(Int, r̃)

    fq = q̃ - q
    fr = r̃ - r

    # Helper which respects the finite grid.
    function grid_index(q::Int, r::Int)
        if max(abs(q), abs(r), abs(q + r)) > momentum_grid.num_layers
            return -1
        end

        return axial_to_triangular_index(q, r)
    end

    if fq + fr <= 1
        i1 = grid_index(q,     r)
        i2 = grid_index(q + 1, r)
        i3 = grid_index(q,     r + 1)

        if i1 != -1 && i2 != -1 && i3 != -1
            return (
                (1 - fq - fr) * values[i1] +
                fq * values[i2] +
                fr * values[i3]
            )
        end
    else
        i1 = grid_index(q + 1, r + 1)
        i2 = grid_index(q,     r + 1)
        i3 = grid_index(q + 1, r)

        if i1 != -1 && i2 != -1 && i3 != -1
            return (
                (fq + fr - 1) * values[i1] +
                (1 - fq) * values[i2] +
                (1 - fr) * values[i3]
            )
        end
    end

    return NaN
end

using ITensors, Parameters, StaticArrays, NaturalNeighbours

struct ContourSegment
    p1::Tuple{Float64, Float64}
    p2::Tuple{Float64, Float64}
end


function contour_edge_intersection(
    p1,
    p2,
    occ1::Float64,
    occ2::Float64,
    level::Float64
)
    t = (level - occ1) / (occ2 - occ1)

    return (
        (1 - t) * p1[1] + t * p2[1],
        (1 - t) * p1[2] + t * p2[2],
    )
end


function triangle_contour_segment(
    p1,
    p2,
    p3,
    val1::Float64,
    val2::Float64,
    val3::Float64,
    level::Float64
)
    intersections = Tuple{Float64, Float64}[]

    edges = (
        (p1, p2, val1, val2),
        (p2, p3, val2, val3),
        (p3, p1, val3, val1),
    )

    for (pa, pb, va, vb) in edges
        if (va - level) * (vb - level) < 0
            push!(
                intersections,
                contour_edge_intersection(
                    pa, pb,
                    va, vb,
                    level
                )
            )
        end
    end

    if length(intersections) == 2
        return ContourSegment(
            intersections[1],
            intersections[2],
        )
    end

    return nothing
end


function points_equal(p1, p2, tol)
    return hypot(
        p1[1] - p2[1],
        p1[2] - p2[2],
    ) < tol
end


function connect_contour_segments(
    segments;
    tol = 1e-10,
)
    remaining = copy(segments)
    contours = Vector{Vector{Tuple{Float64, Float64}}}()

    while !isempty(remaining)

        segment = popfirst!(remaining)

        contour = [
            segment.p1,
            segment.p2,
        ]

        while true
            current = contour[end]

            match_index = nothing
            next_point = nothing

            for (i, candidate) in enumerate(remaining)

                if points_equal(current, candidate.p1, tol)
                    match_index = i
                    next_point = candidate.p2
                    break

                elseif points_equal(current, candidate.p2, tol)
                    match_index = i
                    next_point = candidate.p1
                    break
                end
            end

            if match_index === nothing
                break
            end

            deleteat!(remaining, match_index)
            push!(contour, next_point)

            if points_equal(contour[end], contour[1], tol)
                break
            end
        end

        push!(contours, contour)
    end

    return contours
end

function _direction_slice_geometry(
    k_points,
    direction,
    offset::Real,
    interpolation_resolution::Int
)
    direction_vals = try
        collect(direction)
    catch
        throw(ArgumentError(
            "`direction` must be convertible to a two-component vector."
        ))
    end

    if length(direction_vals) != 2
        throw(ArgumentError(
            "`direction` must have exactly two components."
        ))
    end

    direction_vec = SVector{2, Float64}(
        direction_vals[1],
        direction_vals[2]
    )

    direction_norm = norm(direction_vec)
    if iszero(direction_norm)
        throw(ArgumentError("`direction` must be nonzero."))
    end

    direction_hat = direction_vec / direction_norm

    # direction_hat is 90° counterclockwise from offset_hat
    offset_hat = SVector(
        direction_hat[2],
        -direction_hat[1]
    )

    k_offset = Float64(offset) * offset_hat

    hull_vertices = convex_hull(k_points)
    hull_polygon = VPolygon(hull_vertices)

    hull_s_vals = [
        dot(k - k_offset, direction_hat)
        for k in hull_vertices
    ]

    s_grid = LinRange(
        minimum(hull_s_vals),
        maximum(hull_s_vals),
        interpolation_resolution
    )

    slice_k_points = [
        k_offset + s * direction_hat
        for s in s_grid
    ]

    return (
        direction_hat,
        hull_polygon,
        s_grid,
        slice_k_points
    )
end

function get_grid_slice(
    grid::TriangularGrid,
    axis::TriangularAxis;
    atol::Real = 1e-10
)
    base_angle = if axis.family == VertexAxis
        0.0
    elseif axis.family == EdgeAxis
        π / 6
    else
        error("Unknown triangular axis family $(axis.family)")
    end

    θ = grid.offset_angle + base_angle + (axis.axis - 1) * π / 3

    e_parallel = SVector(cos(θ), sin(θ))
    e_perp = SVector(-sin(θ), cos(θ))

    gridpoints = get_momentum_gridpoints(grid)

    slice = [
        (iblock, ik_vals, k)
        for (iblock, (ik_vals, k)) in enumerate(gridpoints)
        if abs(dot(k, e_perp)) <= atol
    ]

    sort!(slice; by = x -> dot(x[3], e_parallel))

    return slice
end

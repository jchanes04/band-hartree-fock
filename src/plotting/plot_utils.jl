using ITensors, Parameters, StaticArrays, NaturalNeighbours

struct ContourSegment
    p1::Tuple{Float64, Float64}
    p2::Tuple{Float64, Float64}
end


function contour_edge_intersection(
    p1,
    p2,
    occ1::Real,
    occ2::Real,
    level::Real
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
    val1::Real,
    val2::Real,
    val3::Real,
    level::Real
)
    all(isfinite, (val1, val2, val3, level)) || return nothing
    val1 == val2 == val3 == level && return nothing
    intersections = Tuple{Float64, Float64}[]

    edges = (
        (p1, p2, val1, val2),
        (p2, p3, val2, val3),
        (p3, p1, val3, val1),
    )

    for (pa, pb, va, vb) in edges
        if va == level
            point = (Float64(pa[1]), Float64(pa[2]))
            point in intersections || push!(intersections, point)
        end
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
    remaining = ContourSegment[]
    for segment in segments
        points_equal(segment.p1, segment.p2, tol) && continue
        duplicate = any(remaining) do other
            (points_equal(segment.p1, other.p1, tol) && points_equal(segment.p2, other.p2, tol)) ||
                (points_equal(segment.p1, other.p2, tol) && points_equal(segment.p2, other.p1, tol))
        end
        duplicate || push!(remaining, segment)
    end
    contours = Vector{Vector{Tuple{Float64, Float64}}}()

    while !isempty(remaining)

        segment = popfirst!(remaining)

        contour = [
            segment.p1,
            segment.p2,
        ]

        while true
            match_index = nothing
            next_point = nothing
            prepend = false

            for (i, candidate) in enumerate(remaining)

                if points_equal(contour[end], candidate.p1, tol)
                    match_index = i
                    next_point = candidate.p2
                    break

                elseif points_equal(contour[end], candidate.p2, tol)
                    match_index = i
                    next_point = candidate.p1
                    break
                elseif points_equal(contour[1], candidate.p1, tol)
                    match_index = i
                    next_point = candidate.p2
                    prepend = true
                    break
                elseif points_equal(contour[1], candidate.p2, tol)
                    match_index = i
                    next_point = candidate.p1
                    prepend = true
                    break
                end
            end

            if match_index === nothing
                break
            end

            deleteat!(remaining, match_index)
            prepend ? pushfirst!(contour, next_point) : push!(contour, next_point)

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
    interpolation_resolution >= 2 || throw(ArgumentError(
        "interpolation_resolution must be at least 2."))
    isfinite(offset) || throw(ArgumentError("offset must be finite."))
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
    if !isfinite(direction_norm) || iszero(direction_norm)
        throw(ArgumentError("`direction` must be finite and nonzero."))
    end

    direction_hat = direction_vec / direction_norm

    # direction_hat is 90° counterclockwise from offset_hat
    offset_hat = SVector(
        direction_hat[2],
        -direction_hat[1]
    )

    k_offset = Float64(offset) * offset_hat

    hull_vertices = convex_hull(k_points)
    hull_polygon = length(hull_vertices) >= 3 ? VPolygon(hull_vertices) : nothing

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
    θ = get_axis_angle(grid, axis)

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

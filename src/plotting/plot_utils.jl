using ITensors, Parameters

struct ContourSegment
    p1::Tuple{Float64, Float64}
    p2::Tuple{Float64, Float64}
end


function contour_edge_intersection(
    p1,
    p2,
    occ1::Float64,
    occ2::Float64,
)
    t = (0.5 - occ1) / (occ2 - occ1)

    return (
        (1 - t) * p1[1] + t * p2[1],
        (1 - t) * p1[2] + t * p2[2],
    )
end


function triangle_contour_segment(
    p1,
    p2,
    p3,
    occ1::Float64,
    occ2::Float64,
    occ3::Float64,
)
    intersections = Tuple{Float64, Float64}[]

    edges = (
        (p1, p2, occ1, occ2),
        (p2, p3, occ2, occ3),
        (p3, p1, occ3, occ1),
    )

    for (pa, pb, va, vb) in edges
        if (va - 0.5) * (vb - 0.5) < 0
            push!(
                intersections,
                contour_edge_intersection(
                    pa, pb, va, vb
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
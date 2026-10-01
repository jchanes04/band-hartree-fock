@enum TriangularAxisFamily begin
    VertexAxis
    EdgeAxis
end

struct TriangularAxis
    family::TriangularAxisFamily
    axis::Int

    function TriangularAxis(family::TriangularAxisFamily, axis::Int)
        axis in 1:3 || throw(ArgumentError("axis must be in 1:3"))
        new(family, axis)
    end
end

function get_axis_angle(grid::TriangularGrid, axis::TriangularAxis)
    base_angle = axis.family == VertexAxis ? 0.0 : π / 6
    return grid.offset_angle + base_angle + (axis.axis - 1) * π / 3
end

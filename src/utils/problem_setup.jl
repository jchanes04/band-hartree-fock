using ..BandHartreeFock

function construct_uniform_grid(
    num_points::Tuple{Int64, Int64, Int64}, kx_rad::Float64, ky_rad::Float64, kz_rad::Float64
)
    return UniformGrid(
        num_points, kx_rad, ky_rad, kz_rad
    )
end

function construct_folded_structure(Q_vectors::NTuple{N, Tuple{Float64, Float64, Float64}}) where N
    return FoldedMomentum(
        Q_vectors
    )
end
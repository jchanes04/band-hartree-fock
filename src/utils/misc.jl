using Parameters, LinearAlgebra, ITensors, Roots
using ..BandHartreeFock

function n_F(E, μ, T)
    return 1.0 / (exp((E - μ)/T) + 1.0)
end

function expected_filling(energy_tens::ITensor, μ::Real; T::Real=0.1)
    return sum(map(x -> n_F(x, μ, T), energy_tens))
end

function find_μ(energy_tens::ITensor, num_filled_states::Real; T::Real=0.1)
    min_μ = minimum(energy_tens)
    max_μ = maximum(energy_tens)

    return find_zero(μ -> expected_filling(energy_tens, μ, T=T) - num_filled_states, (min_μ, max_μ))
end

function onehots(indices::NTuple{N, Index}, values::NTuple{N, Int64}) where N
    return reduce(
        *,
        onehot(idx => idx_val) for (idx, idx_val) in zip(indices, values)
    )
end

function wrap_index(idx::Index, val::Int64)
    return mod1(val, dim(idx))
end

function get_momentum_gridpoints(momentum_grid::MG) where MG <: UniformGrid
    kx_rad = momentum_grid.kx_rad
    ky_rad = momentum_grid.ky_rad
    kz_rad = momentum_grid.kz_rad
    N_kx, N_ky, N_kz = momentum_grid.num_points
    wrap_x, wrap_y, wrap_z = momentum_grid.wrap_edges

    if N_kx == 1
        kx_grid = [0.0]
    elseif wrap_x
        kx_grid = range(-kx_rad, kx_rad - (2 * kx_rad) / N_kx, length=N_kx)
    else
        kx_grid = range(-kx_rad, kx_rad, length=N_kx)
    end
    if N_ky == 1
        ky_grid = [0.0]
    elseif wrap_y
        ky_grid = range(-ky_rad, ky_rad - (2 * ky_rad) / N_ky, length=N_ky)
    else
        ky_grid = range(-ky_rad, ky_rad, length=N_ky)
    end
    if N_kz == 1
        kz_grid = [0.0]
    elseif wrap_z
        kz_grid = range(-kz_rad, kz_rad - (2 * kz_rad) / N_kz, length=N_kz)
    else
        kz_grid = range(-kz_rad, kz_rad, length=N_kz)
    end

    return kx_grid, ky_grid, kz_grid
end

# The bare Hamiltonian lives on the original grid. Folded spectra diagonalize
# its RBZ blocks; bare unfolded samples retain the original orbital bands.
function _band_spectrum(problem, solver_settings = nothing; reduced = false)
    folded = problem.momentum_structure isa FoldedMomentum
    if folded && (solver_settings === nothing || problem.interaction isa NoInteraction)
        if reduced || solver_settings !== nothing
            energies, states, _ = diagonalize_folded_hamiltonian(
                problem, fold_full_tensor(problem, problem.hamiltonian))
            return energies, states
        end
    end
    return solver_settings === nothing ? get_noninteracting_bands(problem) :
        get_interacting_bands(problem, solver_settings)
end

function _check_bands(energies, band_nums)
    max_band = maximum(length, energies)
    bands = band_nums === nothing ? collect(1:max_band) : collect(band_nums)
    all(b -> 1 <= b <= max_band, bands) ||
        throw(ArgumentError("Requested bands must lie between 1 and $max_band."))
    return bands
end

# Spectrum and momentum support shared by topology analysis and band plots.
function _band_data(problem, solver_settings = nothing; unfolded::Bool = false)
    folded = problem.momentum_structure isa FoldedMomentum
    reduced = folded && !unfolded
    weighted = folded && unfolded && solver_settings !== nothing
    energies, states = _band_spectrum(problem, solver_settings; reduced)
    points = reduced ? get_RBZ_points(problem) :
        last.(collect(get_momentum_gridpoints(problem.settings.momentum_grid)))
    return (; points, energies, states, reduced, weighted)
end

# Use physical grid connectivity where available, and triangulate RBZ points.
function _sample_triangles(problem, samples)
    grid = problem.settings.momentum_grid
    if !samples.reduced && grid isa TriangularGrid
        return get_grid_triangles(grid)
    elseif !samples.reduced && grid isa ParallelogramGrid
        dims = ntuple(j -> maximum(ik[j] for ik in grid.grid_index_points), 2)
        rows = Dict(ik => i for (i, ik) in enumerate(grid.grid_index_points))
        triangles = NTuple{3, Int}[]
        for j in 1:dims[2]-1, i in 1:dims[1]-1
            a, b, c, d = (rows[(i, j)], rows[(i + 1, j)], rows[(i, j + 1)], rows[(i + 1, j + 1)])
            append!(triangles, [(a, b, d), (a, d, c)])
        end
        return triangles
    end
    length(samples.points) < 3 && return NTuple{3, Int}[]
    hull = convex_hull(samples.points)
    length(hull) < 3 && return NTuple{3, Int}[]
    itp = NaturalNeighbours.interpolate(first.(samples.points), last.(samples.points), zeros(length(samples.points)))
    return collect(NaturalNeighbours.each_solid_triangle(NaturalNeighbours.get_triangulation(itp)))
end


function _compute_chern_number(problem, solver_settings, bands)
    _check_topology_dimension(problem)
    problem.settings.momentum_grid isa ParallelogramGrid &&
        problem.momentum_structure isa UniformMomentum ||
        throw(ArgumentError("Chern number computation requires a uniform-momentum parallelogram grid."))
    field = _compute_berry_curvature(problem, solver_settings; band_selection = bands)
    # Preserve the Chern API's (ik1, ik2) matrix convention. Curvature data
    # uses (ik2, ik1), suitable for a Cartesian heatmap.
    return sum(field.values), permutedims(field.matrix)
end

compute_chern_number(problem::HFProblem, bands::BandSelection = FixedBandSelection([1])) =
    _compute_chern_number(problem, nothing, bands)
compute_chern_number(problem::HFProblem, settings::SolverSettings,
    bands::BandSelection = FixedBandSelection([1])) =
    _compute_chern_number(problem, settings, bands)

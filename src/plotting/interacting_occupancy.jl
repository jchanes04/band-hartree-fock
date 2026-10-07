function plot_filled_states_plane(problem::HFProblem, settings::SolverSettings, filling_frac::Real;
    unfolded::Bool = false, T::Real = 0.01, kwargs...)
    μ = _plot_filling_μ(problem, settings, filling_frac; unfolded, T)
    return _plot_occupancy(problem, settings, μ; unfolded, T, kwargs...)
end

function plot_μ_occupied_states_plane(problem::HFProblem, settings::SolverSettings, μ::Real; kwargs...)
    return _plot_occupancy(problem, settings, μ; kwargs...)
end

function plot_filled_fermi_surface(problem::HFProblem, settings::SolverSettings, filling_frac::Real;
    unfolded::Bool = false, T::Real = 0.01, kwargs...)
    μ = _plot_filling_μ(problem, settings, filling_frac; unfolded, T)
    return _plot_fermi_surface(problem, settings, μ; unfolded, T, kwargs...)
end

function plot_μ_occupied_fermi_surface(problem::HFProblem, settings::SolverSettings, μ::Real; kwargs...)
    return _plot_fermi_surface(problem, settings, μ; kwargs...)
end

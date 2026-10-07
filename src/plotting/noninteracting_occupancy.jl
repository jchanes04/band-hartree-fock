function plot_filled_states_plane(problem::HFProblem, filling_frac::Real;
    unfolded::Bool = false, T::Real = 0.01, kwargs...)
    μ = _plot_filling_μ(problem, nothing, filling_frac; unfolded, T)
    return _plot_occupancy(problem, nothing, μ; unfolded, T, kwargs...)
end

function plot_μ_occupied_states_plane(problem::HFProblem, μ::Real; kwargs...)
    return _plot_occupancy(problem, nothing, μ; kwargs...)
end

function plot_filled_fermi_surface(problem::HFProblem, filling_frac::Real;
    unfolded::Bool = false, T::Real = 0.01, kwargs...)
    μ = _plot_filling_μ(problem, nothing, filling_frac; unfolded, T)
    return _plot_fermi_surface(problem, nothing, μ; unfolded, T, kwargs...)
end

function plot_μ_occupied_fermi_surface(problem::HFProblem, μ::Real; kwargs...)
    return _plot_fermi_surface(problem, nothing, μ; kwargs...)
end

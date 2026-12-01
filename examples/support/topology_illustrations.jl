module TopologyIllustrations

get!(ENV, "GKSwstype", "100")
using Printf, Plots
using BandHartreeFock.Utils, BandHartreeFock.Analysis
include("artifacts.jl")

# Special-case analytic checks for h(k) = (sin kx, sin ky, m+cos kx+cos ky).sigma.
# Signs follow the library's positively oriented overlap-product convention.
analytic_chern(m) = -(sign(m+2)+sign(m-2)-2sign(m))/2
analytic_gap(m) = 2minimum(abs, (m+2, m, m-2))
function analytic_curvature(k, m)
    cx, cy = cos(k[1]), cos(k[2])
    radius = sqrt(sin(k[1])^2+sin(k[2])^2+(m+cx+cy)^2)
    return -(cx+cy+m*cx*cy)/(2radius^3)
end

"""Create a mass sweep and Berry-curvature figure from the standalone QWZ example."""
function write_illustrations(example; solve, output_dir)
    masses = sort(unique(vcat([-3.0, -2.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.5, 3.0], example.mass)))
    cases = [m == example.mass ? example : solve(; mass=m, num_k_points=example.num_k_points) for m in masses]
    reference_cherns, reference_gaps = Float64[], Float64[]
    flux_errors, spectrum_errors, total_cherns = Float64[], Float64[], Float64[]
    for case in cases
        grid = case.problem.settings.momentum_grid
        points = last.(collect(get_momentum_gridpoints(grid)))
        area = (2pi)^2/prod(case.num_k_points)
        push!(reference_cherns, area*sum(k -> analytic_curvature(k, case.mass), points)/(2pi))
        expected_gap = 2minimum(k -> sqrt(sin(k[1])^2+sin(k[2])^2+
            (case.mass+cos(k[1])+cos(k[2]))^2), points)
        push!(reference_gaps, expected_gap)
        push!(spectrum_errors, abs(case.gap-expected_gap))
        push!(flux_errors, abs(sum(case.berry.values)-case.chern))
        push!(total_cherns, first(compute_chern_number(case.problem, FixedBandSelection([1, 2]))))
    end
    gapless_rejected = all((-2.0, 0.0, 2.0)) do m
        try
            solve(; mass=m, num_k_points=example.num_k_points)
            false
        catch err
            err isa ArgumentError
        end
    end
    checks = [
        "Chern numbers match the Dirac-mass phase diagram" =>
            all(abs(case.chern-analytic_chern(case.mass)) < 1e-10 for case in cases),
        "Analytic Berry-curvature integral matches each Chern number" =>
            maximum(abs.(reference_cherns .- getproperty.(cases, :chern))) < 5e-4,
        "Berry plaquette fluxes sum to the Chern number" => maximum(flux_errors) < 1e-12,
        "Chern and Berry matrices have the documented orientations" =>
            all(case.flux_matrix ≈ permutedims(case.berry.matrix) for case in cases),
        "Both bands together have zero Chern number" => maximum(abs, total_cherns) < 1e-10,
        "Sampled gaps match the analytic dispersion" => maximum(spectrum_errors) < 1e-12,
        "Gapless transition masses are rejected" => gapless_rejected,
    ]
    rows = [(case.mass, case.chern, analytic_chern(case.mass), reference_cherns[i],
        case.gap, analytic_gap(case.mass)) for (i, case) in enumerate(cases)]
    write_artifacts(output_dir; title="Qi–Wu–Zhang topological transitions",
        parameters="Periodic grid: `$(example.num_k_points)`; occupied band: 1.",
        columns=["Mass", "Chern", "Expected Chern", "Analytic curvature integral", "Sampled gap", "Infinite-grid gap"],
        rows, checks, figure="topology.png", description_link="../../README.md", notes=[
            "The invariant changes at gap closings m=-2, 0, 2. No Chern number is assigned at a closing.",
            "Curvature colors show Omega = 2pi times the plaquette flux divided by its area. The API itself returns flux/(2pi), not curvature per area.",
            "Sampled and infinite-grid gaps can differ because a finite grid may miss the minimum. These are noninteracting band-topology checks, with no HF iteration."])
    require_checks(checks)

    guide = sort(unique(vcat(collect(range(-3.2, 3.2; length=401)), [-2.0, 0.0, 2.0])))
    chern_panel = plot(guide, [m in (-2, 0, 2) ? NaN : analytic_chern(m) for m in guide];
        color=:gray50, linestyle=:dash, linewidth=2, label="Analytic phases",
        xlabel="Mass m", ylabel="Lower-band Chern number", title="Changes in band topology",
        yticks=-1:1, legend=:bottomright, framestyle=:box)
    scatter!(chern_panel, masses, getproperty.(cases, :chern); color="#1764AB", label="Library", markersize=5)
    gap_panel = plot(guide, analytic_gap.(guide); color=:gray50, linestyle=:dash,
        label="Infinite-grid gap", xlabel="Mass m", ylabel="Band gap",
        title="Transitions require gap closings", legend=:top, framestyle=:box)
    scatter!(gap_panel, masses, getproperty.(cases, :gap); color="#1764AB", label="Sampled gap", markersize=5)
    selected = [cases[findfirst(case -> case.mass == m, cases)] for m in (-1.0, 1.0)]
    omega = [case.berry.matrix*(2pi)/((2pi)^2/prod(case.num_k_points)) for case in selected]
    limit = maximum(matrix -> maximum(abs, matrix), omega)
    panels = [chern_panel, gap_panel]
    for (case, matrix) in zip(selected, omega)
        grid = case.problem.settings.momentum_grid
        x = sort(unique(k[1]/pi for k in grid.grid_k_points)) .+ 1/case.num_k_points[1]
        y = sort(unique(k[2]/pi for k in grid.grid_k_points)) .+ 1/case.num_k_points[2]
        push!(panels, heatmap(x, y, matrix; xlabel="kx / π", ylabel="ky / π",
            title="Berry curvature: m=$(case.mass), C=$(round(Int, case.chern))",
            color=:RdBu, clims=(-limit, limit), colorbar_title="Ω", framestyle=:box))
    end
    savefig(plot(panels...; layout=(2, 2), size=(1100, 800), margin=5Plots.mm, dpi=160),
        joinpath(output_dir, "topology.png"))
    open(joinpath(output_dir, "berry_curvature.csv"), "w") do io
        println(io, "mass,kx_anchor,ky_anchor,flux_over_2pi")
        for case in selected, (point, value) in zip(case.berry.points, case.berry.values)
            println(io, join((case.mass, point[1], point[2], value), ','))
        end
    end
    return (; cases, checks)
end

end # module

module InteractingTopologyIllustrations

get!(ENV, "GKSwstype", "100")
using Printf, Roots, LinearAlgebra, ITensors, Plots
using BandHartreeFock.Utils, BandHartreeFock.Analysis, BandHartreeFock.HartreeFock
include("artifacts.jl")

analytic_chern(m) = -(sign(m+2)+sign(m-2)-2sign(m))/2
binary_entropy_term(x) = x <= 0 || x >= 1 ? 0.0 : x*log(x)+(1-x)*log1p(-x)

# Independent scalar reduction for the uniform, symmetry-preserving QWZ state.
# This reference is deliberately separate from the general tensor HF workflow.
function scalar_reference(points, bare_mass, coupling, temperature)
    gamma = [cos(k[1])+cos(k[2]) for k in points]
    transverse = [sin(k[1])^2+sin(k[2])^2 for k in points]
    radius(m) = sqrt.(transverse .+ (m .+ gamma).^2)
    thermal(r) = r < 1e-12 ? 1/(2temperature) : tanh(r/(2temperature))/r
    polarization(m) = -sum((m .+ gamma) .* thermal.(radius(m)))/length(points)
    mass = coupling == 0 ? bare_mass : find_zero(
        m -> m-bare_mass+coupling*polarization(m)/2,
        (bare_mass-coupling/2, bare_mass), Bisection())
    r = radius(mass)
    p = polarization(mass)
    kinetic = -sum((transverse .+ (bare_mass .+ gamma).*(mass .+ gamma)) .* thermal.(r))/length(points)
    energy = kinetic+coupling*(1-p^2)/4
    upper_occupation = [exp(-value/temperature)/(1+exp(-value/temperature)) for value in r]
    free_energy = energy+2temperature*sum(binary_entropy_term, upper_occupation)/length(points)
    critical_coupling = 2*(bare_mass+2)/polarization(-2.0)
    return (; mass, polarization=p, gap=2minimum(r), energy, free_energy, critical_coupling)
end

function local_reference(case)
    orb = case.problem.settings.iorbs.orb
    matrices = [Array(block, orb, orb') for block in case.result.ρ_final.tensors]
    local_density = sum(matrices)/length(matrices)
    sigma = case.coupling .* [local_density[2, 2] -local_density[1, 2];
        -local_density[2, 1] local_density[1, 1]]
    bands, _ = get_interacting_bands(case.problem, case.solver_settings)
    spectrum_error = maximum(maximum(abs.(values-eigvals(Hermitian(Array(block, orb, orb')+sigma))))
        for (block, values) in zip(case.problem.hamiltonian.tensors, bands))
    return (; density=real(tr(local_density)), coherence=abs(local_density[1, 2]), spectrum_error)
end

"""Sweep repulsion at fixed bare QWZ mass, then save independent checks and plots."""
function write_illustrations(example; solve, output_dir)
    points = last.(collect(get_momentum_gridpoints(example.problem.settings.momentum_grid)))
    reference(u) = scalar_reference(points, example.bare_mass, u, example.temperature)
    critical = reference(0.0).critical_coupling
    couplings = sort(unique(vcat([0.0, 1.0, 2.0, 3.0, 4.0,
        max(0.0, critical-0.15), critical, critical+0.15], example.coupling)))
    cases = [u == example.coupling ? example : solve(; coupling=u,
        bare_mass=example.bare_mass, temperature=example.temperature,
        num_k_points=example.num_k_points) for u in couplings]
    references = reference.(couplings)
    local_checks = local_reference.(cases)
    closing = cases[findfirst(==(critical), couplings)]
    gapped = filter(case -> case.gap > 1e-7, cases)
    checks = [
        "All HF solves converged" => all(case.result.converged for case in cases),
        "Half filling is preserved" => maximum(abs(r.density-1) for r in local_checks) < 1e-10,
        "Average interorbital coherence vanishes" => maximum(r.coherence for r in local_checks) < 1e-8,
        "HF bands match the independent local self-energy" => maximum(r.spectrum_error for r in local_checks) < 1e-8,
        "Polarization and mass agree with scalar self-consistency" => all(
            abs(case.orbital_polarization-r.polarization) < 1e-6 && abs(case.effective_mass-r.mass) < 1e-6
            for (case, r) in zip(cases, references)),
        "Energy and free energy match the scalar reference" => all(
            abs(case.energy-r.energy) < 5e-7 && abs(case.free_energy-r.free_energy) < 5e-7
            for (case, r) in zip(cases, references)),
        "Gapped HF Chern numbers match the effective-mass phases" => all(
            abs(case.chern-analytic_chern(case.effective_mass)) < 1e-10 for case in gapped),
        "Bare topology stays fixed while the HF topology changes" =>
            all(abs(case.bare_chern+1) < 1e-10 for case in cases) &&
            abs(first(cases).chern+1) < 1e-10 && abs(last(cases).chern) < 1e-10,
        "HF Berry fluxes sum to the Chern number" => all(
            abs(sum(case.berry.values)-case.chern) < 1e-12 for case in gapped),
        "The transition closes the HF gap and has no assigned invariant" =>
            closing.gap < 1e-7 && isnan(closing.chern) && closing.berry === nothing,
    ]
    rows = [(case.coupling, case.orbital_polarization, case.effective_mass, case.gap,
        case.chern, case.bare_chern, case.energy, case.free_energy, last(case.result.errors)) for case in cases]
    write_artifacts(output_dir; title="Interaction-driven QWZ transition",
        parameters="Fixed bare mass `$(example.bare_mass)`, T=`$(example.temperature)`, grid `$(example.num_k_points)`.",
        columns=["U", "Orbital polarization", "Effective mass", "HF gap", "HF Chern", "Bare Chern", "E/cell", "F/cell", "Residual"],
        rows, checks, figure="topology.png", description_link="../../README.md", notes=[
            "The finite-grid scalar reference predicts a closing at U=$critical. The bare mass and hopping are unchanged throughout the sweep.",
            "Only gapped HF bands receive a Chern number. NaN denotes the gap-closing solution, where the occupied-band invariant is undefined.",
            "The scalar reference solves m_eff=m-U*p_z/2 independently of the library's tensor HF solver. It also checks the interaction double-counting correction and entropy.",
            "These results describe the uniform HF ansatz, not an exact many-body phase boundary or a search over all competing orders."])
    require_checks(checks)

    guide = collect(range(0.0, maximum(couplings); length=161))
    guide_references = reference.(guide)
    chern_panel = plot(guide, fill(example.bare_chern, length(guide)); linestyle=:dash,
        color=:gray50, label="Bare bands", xlabel="Repulsion U", ylabel="Lower-band Chern number",
        title="Interaction changes the HF topology", yticks=-1:0, legend=:right, framestyle=:box)
    plot!(chern_panel, couplings, getproperty.(cases, :chern); marker=:circle, color="#1764AB", label="HF bands")
    vline!(chern_panel, [critical]; color=:gray60, linestyle=:dot, label="Gap closing")
    gap_panel = plot(guide, getproperty.(guide_references, :gap); linestyle=:dash,
        color=:gray50, label="Scalar HF reference", xlabel="Repulsion U", ylabel="Band gap",
        title="Gap closes and reopens", legend=:topleft, framestyle=:box)
    scatter!(gap_panel, couplings, getproperty.(cases, :gap); color="#1764AB", label="Tensor HF", markersize=4)
    selected = [first(cases), last(cases)]
    omega = [case.berry.matrix*(2pi)/((2pi)^2/prod(case.num_k_points)) for case in selected]
    limit = maximum(matrix -> maximum(abs, matrix), omega)
    panels = [chern_panel, gap_panel]
    for (case, matrix) in zip(selected, omega)
        grid = case.problem.settings.momentum_grid
        x = sort(unique(k[1]/pi for k in grid.grid_k_points)) .+ 1/case.num_k_points[1]
        y = sort(unique(k[2]/pi for k in grid.grid_k_points)) .+ 1/case.num_k_points[2]
        push!(panels, heatmap(x, y, matrix; xlabel="kx / π", ylabel="ky / π",
            title="HF curvature: U=$(case.coupling), C=$(round(Int, case.chern))",
            color=:RdBu, clims=(-limit, limit), colorbar_title="Ω", framestyle=:box))
    end
    savefig(plot(panels...; layout=(2, 2), size=(1100, 800), margin=5Plots.mm, dpi=160),
        joinpath(output_dir, "topology.png"))
    open(joinpath(output_dir, "berry_curvature.csv"), "w") do io
        println(io, "coupling,kx_anchor,ky_anchor,flux_over_2pi")
        for case in selected, (point, value) in zip(case.berry.points, case.berry.values)
            println(io, join((case.coupling, point[1], point[2], value), ','))
        end
    end
    return (; cases, checks, critical_coupling=critical)
end

end # module

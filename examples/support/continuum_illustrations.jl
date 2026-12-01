module ContinuumIllustrations

get!(ENV, "GKSwstype", "100")
using Printf, Roots, Plots
using ITensors, BandHartreeFock, BandHartreeFock.Utils
using BandHartreeFock.HartreeFock, BandHartreeFock.Analysis
include("artifacts.jl")

fermi(energy, mu, temperature) = 1/(1+exp((energy-mu)/temperature))
softplus(x) = max(x, 0)+log1p(exp(-abs(x)))
binary_entropy_term(x) = x <= 0 || x >= 1 ? 0.0 : x*log(x)+(1-x)*log1p(-x)

# Independent spin-diagonal identities for this contact-interaction model:
# Sigma_up = g*n_down, Sigma_down = g*n_up, E_int/area = g*n_up*n_down.
function contact_checks(example)
    grid = example.problem.settings.momentum_grid
    points = last.(collect(get_momentum_gridpoints(grid)))
    kinetic = [sum(abs2, k)/2 for k in points]
    spin = example.problem.settings.iorbs.spin
    matrices = [Array(block, spin, spin') for block in example.result.ρ_final.tensors]
    occupation = [real(matrix[s, s]) for matrix in matrices, s in 1:2]
    weight = example.spacing^2/(2pi)^2
    populations = weight*vec(sum(occupation; dims=1))
    shifts = example.coupling .* reverse(populations)
    temperature, density = example.temperature, example.density
    number(mu) = weight*sum(fermi(e+shift, mu, temperature) for e in kinetic, shift in shifts)
    mu = find_zero(mu -> number(mu)-density,
        (-max(1.0, 10temperature), maximum(kinetic)+maximum(shifts)+max(1.0, 10temperature)), Bisection())
    expected = [fermi(e+shift, mu, temperature) for e in kinetic, shift in shifts]
    expected_energy = weight*sum(kinetic .* vec(sum(occupation; dims=2)))+
        example.coupling*prod(populations)
    expected_free_energy = expected_energy+temperature*weight*sum(binary_entropy_term, occupation)
    bands, _ = get_interacting_bands(example.problem, example.solver_settings)
    spectrum_error = maximum(maximum(abs.(values-sort(e .+ shifts))) for (e, values) in zip(kinetic, bands))
    # Infinite-cutoff 2D DOS gives n_sigma = T/(2pi) log(1+exp((mu-Sigma_sigma)/T)).
    continuum_populations = temperature/(2pi) .* softplus.((mu .- shifts)/temperature)
    dos_error = maximum(abs.(continuum_populations-populations))/density
    boundary = [i for (i, k) in enumerate(points) if any(a ->
        abs(k[a]) >= (example.num_k_points[a]-1)*example.spacing/2-1e-12, 1:2)]
    return (; populations, occupation, kinetic, points, mu, dos_error,
        energy_error=abs(example.energy-expected_energy),
        free_energy_error=abs(example.free_energy-expected_free_energy), spectrum_error,
        stationarity_error=maximum(abs.(occupation-expected)),
        coherence=maximum(matrix -> abs(matrix[1, 2]), matrices),
        boundary_occupation=maximum(occupation[boundary, :]))
end

"""Plot representative weak/strong-coupling states of the continuum Stoner example."""
function write_illustrations(example; solve, output_dir)
    couplings = sort(unique(vcat([0.0, 4.0, 8.0], example.coupling)))
    cases = [g == example.coupling ? example : solve(; coupling=g,
        particle_density=example.target_density, temperature=example.temperature,
        num_k_points=example.num_k_points, spacing=example.spacing) for g in couplings]
    references = contact_checks.(cases)
    strong_index = findfirst(case -> case.coupling == 8.0, cases)
    strong, reference = cases[strong_index], references[strong_index]

    # A spin-balanced comparison uses the same Hamiltonian, density, and temperature.
    initial = get_noninteracting_state(strong.problem;
        filling_frac=strong.filling_frac, temperature=strong.temperature)
    uniform_settings = SolverSettings(key=:unpolarized, method=ODAMethod(
        ρ0=initial, filling_frac=strong.filling_frac, temperature=strong.temperature,
        max_iter=500, termwise_tol=1e-9))
    uniform_result = get_interacting_result(strong.problem, uniform_settings; logging=false)
    uniform_free_energy = compute_free_energy(strong.problem, uniform_result; temperature=strong.temperature)
    checks = [
        "All HF solves converged" => all(case.result.converged for case in cases) && uniform_result.converged,
        "Physical density is preserved" => all(abs(case.density-case.target_density) < 1e-10 for case in cases),
        "Continuum momentum weights are correct" => all(
            abs(get_momentum_weight(case.problem.settings.momentum_grid)-case.spacing^2/(2pi)^2) < 1e-15 for case in cases),
        "Continuum grids have open boundaries" => all(!case.problem.settings.momentum_grid.wrap_edges for case in cases),
        "Contact HF spectra have the expected opposite-spin shifts" => maximum(r.spectrum_error for r in references) < 1e-9,
        "Interaction energies equal g*n_up*n_down" => maximum(r.energy_error for r in references) < 1e-10,
        "Free energies include the spin-resolved entropy" => maximum(r.free_energy_error for r in references) < 1e-10,
        "Densities satisfy the stationary Fermi equations" => maximum(r.stationarity_error for r in references) < 1e-7,
        "Spin-diagonal solutions stay spin diagonal" => maximum(r.coherence for r in references) < 1e-12,
        "Weak coupling restores spin balance" => all(abs(case.polarization) < 1e-4 for case in cases if case.coupling in (0.0, 4.0)),
        "Strong coupling produces polarization" => abs(strong.polarization) > 0.95,
        "Polarization lowers the strong-coupling free energy" => strong.free_energy < uniform_free_energy-1e-5,
        "Infinite-cutoff continuum DOS agrees within two percent" => maximum(r.dos_error for r in references) < 0.02,
        "The momentum cutoff has negligible occupation" => maximum(r.boundary_occupation for r in references) < 1e-8,
    ]
    rows = [(case.coupling, r.populations[1], r.populations[2], case.polarization,
        case.energy/case.density, case.free_energy/case.density, last(case.result.errors))
        for (case, r) in zip(cases, references)]
    gain = (strong.free_energy-uniform_free_energy)/strong.density
    write_artifacts(output_dir; title="Continuum Stoner spin polarization",
        parameters="`hbar=M=k_B=1`, target density `$(example.target_density)`, T=`$(example.temperature)`, grid `$(example.num_k_points)`, spacing `$(example.spacing)`.",
        columns=["g", "n_up", "n_down", "Polarization", "E/particle", "F/particle", "Residual"],
        rows, checks, figure="stoner.png", notes=[
            "At g=8, F_polarized/n - F_balanced/n = $gain. The comparison is at the same total density and temperature.",
            "The T=0 infinite-cutoff HF criterion is g_c=2pi. The finite-temperature points illustrate two regimes; they do not locate a finite-temperature critical coupling.",
            "Maximum relative error against the infinite-cutoff finite-temperature DOS: $(maximum(r.dos_error for r in references)). The exact contact energy and spectrum identities are tested on the actual finite grid.",
            "This is a uniform, bare-contact-coupling HF toy model. The spin field is used only in the initial density and is absent from the solved Hamiltonian."])
    require_checks(checks)

    guide = collect(range(0.0, max(8.5, maximum(couplings)); length=401))
    polarization_panel = plot(guide, [g < 2pi ? 0.0 : 1.0 for g in guide];
        linestyle=:dash, color=:gray50, label="T=0 HF guide", xlabel="Contact coupling g",
        ylabel="Spin polarization", title="Repulsion favors spin polarization", legend=:bottomright,
        ylims=(-0.05, 1.05), framestyle=:box)
    scatter!(polarization_panel, couplings, abs.(getproperty.(cases, :polarization));
        color="#1764AB", markersize=6, label="Finite-T library results")
    free_energy_panel = bar(["Balanced", "Polarized"],
        [uniform_free_energy/strong.density, strong.free_energy/strong.density];
        color=[:gray60, "#1764AB"], legend=false, ylabel="Free energy / particle",
        title="Free-energy comparison at g=8", framestyle=:box)
    nx, ny = strong.num_k_points
    x = sort(unique(k[1] for k in reference.points))
    y = sort(unique(k[2] for k in reference.points))
    imbalance = permutedims(reshape(reference.occupation[:, 1]-reference.occupation[:, 2], nx, ny))
    texture_panel = heatmap(x, y, imbalance; xlabel="kx", ylabel="ky",
        title="Spin imbalance in momentum space", color=:RdBu, clims=(-1, 1),
        colorbar_title="n_up(k) − n_down(k)", framestyle=:box)
    ky = y[argmin(abs.(y))]
    cut = sort([i for (i, k) in enumerate(reference.points) if abs(k[2]-ky) < 1e-12];
        by=i -> reference.points[i][1])
    occupation_panel = plot([reference.points[i][1] for i in cut], reference.occupation[cut, :];
        label=["Spin up" "Spin down"], color=["#1764AB" "#E9A23B"], linewidth=2,
        xlabel="kx", ylabel="Occupation", title="Occupation at ky=$(round(ky; digits=3))",
        legend=:topright, framestyle=:box)
    savefig(plot(polarization_panel, free_energy_panel, texture_panel, occupation_panel;
        layout=(2, 2), size=(1100, 800), margin=6Plots.mm, dpi=160), joinpath(output_dir, "stoner.png"))
    open(joinpath(output_dir, "occupations.csv"), "w") do io
        println(io, "kx,ky,n_up,n_down")
        for (i, point) in enumerate(reference.points)
            println(io, join((point[1], point[2], reference.occupation[i, 1], reference.occupation[i, 2]), ','))
        end
    end
    return (; cases, uniform_result, uniform_free_energy, checks)
end

end # module

function measure_state(problem, settings, result, temperature, order_parameter)
    grid = problem.settings.momentum_grid
    points = Dict(get_momentum_gridpoints(grid))
    _, unfold = get_folding_maps(problem)
    orb = problem.settings.iorbs.orb
    dimension = length(first(values(points)))
    count = length(points)
    charge, bond = 0.0, 0.0
    for (kr, fold) in enumerate(get_folding_indices(problem))
        matrix = reshape(Array(result.ρ_final.tensors[kr], fold, orb, fold', orb'), dim(fold), dim(fold))
        for sector in 1:dim(fold)
            occupation = real(matrix[sector, sector])
            charge += occupation
            bond += occupation*sum(cos, points[unfold[(kr, sector)]])
        end
    end
    order = order_parameter(problem, result.ρ_final)
    abs(imag(order)) < 1e-10 || error("Expected a real checkerboard order parameter.")
    bands, _ = get_interacting_bands(problem, settings)
    raw_gap = minimum(e -> e[2], bands)-maximum(e -> e[1], bands)
    gap = abs(raw_gap) < 1e-12 ? 0.0 : raw_gap
    return (n=charge/count, m=real(order), chi=bond/(dimension*count),
        energy=compute_energy(problem, result),
        free_energy=compute_free_energy(problem, result; temperature),
        gap=gap,
        residual=last(result.errors), iterations=result.n_iter)
end

# Independent scalar reference for an isotropic two-sublattice HF state.
# n_A/B = 1/2 +/- m; chi = <c_i^dagger c_(i+e)>; coordination z = 2D.
# E/site = -2D*t*chi + D*V*(1/4 - m^2 - chi^2).
# The single-particle branches relative to mu=D*V are +/- E_k, where
# E_k^2 = [2(t+V*chi) sum_a cos(k_a)]^2 + (2D*V*m)^2.
# Solve for m and chi using full-BZ scalar sums, without any tensor kernels.
function scalar_reference(problem, temperature; ordered)
    t, V = problem.settings.params.t, problem.settings.params.V0
    momenta = last.(collect(get_momentum_gridpoints(problem.settings.momentum_grid)))
    dimension, count = length(first(momenta)), length(momenta)
    gamma = [sum(cos, k) for k in momenta]
    dispersion(m, chi) = sqrt.((2(t+V*chi).*gamma).^2 .+ (2dimension*V*m)^2)
    thermal(e) = e < eps(Float64) ? 1/(2temperature) : tanh(e/(2temperature))/e
    function solve_bond(m)
        residual(chi) = chi-(t+V*chi)*sum(gamma.^2 .* thermal.(dispersion(m, chi)))/(dimension*count)
        return find_zero(residual, (0.0, 0.5), Bisection())
    end
    gap_equation(m) = dimension*V*sum(thermal, dispersion(m, solve_bond(m)))/count-1
    m = ordered && gap_equation(1e-10) > 0 ?
        find_zero(gap_equation, (1e-10, 0.5), Bisection()) : 0.0
    chi = solve_bond(m)
    energies = dispersion(m, chi)
    energy = -2dimension*t*chi + dimension*V*(0.25-m^2-chi^2)
    # The two branches have equal binary entropy; each full-BZ point counts once.
    occupations = exp.(-energies/temperature) ./ (1 .+ exp.(-energies/temperature))
    entropy_term(f) = f == 0 || f == 1 ? 0.0 : f*log(f)+(1-f)*log1p(-f)
    free_energy = energy+temperature*sum(entropy_term, occupations)/count
    return (; n=0.5, m, chi, energy, free_energy, gap=2minimum(energies))
end

function physics_checks(uniform, cdw, uniform_reference, reference, results)
    reference_error(field) = max(abs(getproperty(uniform, field)-getproperty(uniform_reference, field)),
        field == :m ? abs(abs(cdw.m)-reference.m) : abs(getproperty(cdw, field)-getproperty(reference, field)))
    return [
        "Both solvers converged" => all(result -> result.converged, results),
        "Half filling is preserved" => max(abs(uniform.n-0.5), abs(cdw.n-0.5)) < 1e-10,
        "Control preserves translation symmetry" => abs(uniform.m) < 1e-9,
        "CDW order matches scalar HF" => reference_error(:m) < 5e-7,
        "Bond expectation matches scalar HF" => reference_error(:chi) < 5e-7,
        "Energy matches scalar HF" => reference_error(:energy) < 5e-7,
        "Free energy matches scalar HF" => reference_error(:free_energy) < 5e-7,
        "Sampled band gap matches scalar HF" => reference_error(:gap) < 5e-6,
        "CDW has lower free energy" => (reference.m > 1e-3 ?
            cdw.free_energy < uniform.free_energy-1e-6 : abs(cdw.free_energy-uniform.free_energy) < 1e-7),
    ]
end

# Supplementary validation for the illustrations. The library usage example
# already supplies the solved CDW state and its order parameter.
function compare_with_uniform(example)
    problem, temperature = example.problem, example.temperature
    initial_uniform = get_noninteracting_state(problem; filling_frac=0.5, temperature)
    method = example.solver_settings.method
    uniform_settings = SolverSettings(key=:uniform, method=ODAMethod(
        ρ0=initial_uniform, filling_frac=0.5, temperature=temperature,
        max_iter=method.max_iter, termwise_tol=method.termwise_tol))
    uniform_result = get_interacting_result(problem, uniform_settings; logging=false)
    uniform = measure_state(problem, uniform_settings, uniform_result, temperature, example.order_parameter)
    cdw = measure_state(problem, example.solver_settings, example.result, temperature, example.order_parameter)
    uniform_reference = scalar_reference(problem, temperature; ordered=false)
    reference = scalar_reference(problem, temperature; ordered=true)
    checks = physics_checks(uniform, cdw, uniform_reference, reference, (uniform_result, example.result))
    return (; problem, temperature, uniform_settings, cdw_settings=example.solver_settings,
        uniform_result, cdw_result=example.result, uniform, cdw, reference, checks)
end

module InteractingChernExample

using ITensors, StaticArrays, BandHartreeFock
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters
using BandHartreeFock.Analysis

include("model.jl")
using .QWZModel: construct_hamiltonian

"""Solve an interorbital-repulsion-driven transition of the QWZ Chern insulator."""
function main(; coupling=3.0, bare_mass=-1.0, temperature=0.02, num_k_points=(31, 31))
    isfinite(coupling) && coupling >= 0 || throw(ArgumentError("Use a finite, nonnegative repulsion."))
    isfinite(bare_mass) && -2 < bare_mass < 0 ||
        throw(ArgumentError("Use -2 < bare_mass < 0 for the initial C=-1 phase."))
    isfinite(temperature) && temperature > 0 || throw(ArgumentError("Use a finite, positive temperature."))
    length(num_k_points) == 2 && all(n -> n >= 5 && isodd(n), num_k_points) ||
        throw(ArgumentError("Use an odd 2D grid so the gap-closing momentum k=0 is sampled."))

    # 1. Keep the bare QWZ Hamiltonian fixed while varying the interaction U.
    domain = LatticeBZ((SVector(2pi, 0.0), SVector(0.0, 2pi)))
    grid = construct_parallelogram_grid(domain, num_k_points)
    orb = Index(2, "orb")
    settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid,
        params=(; coupling, bare_mass))
    hamiltonian = construct_hamiltonian(settings, bare_mass)

    # 2. U*n_1*n_2: only different orbital states repel each other.
    # The selected-state callback receives NamedTuples with the key :orb.
    interaction = construct_central_interaction(
        (q, a, b) -> a.orb == b.orb ? 0.0 : coupling,
        settings; orbital_indices=(:orb,))
    problem = HFProblem(; hamiltonian, interaction, settings,
        hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())

    # 3. The bare mass already seeds orbital imbalance. Solve its interaction
    # feedback at half filling instead of inserting a chosen effective mass.
    initial_density = get_noninteracting_state(problem; filling_frac=0.5, temperature)
    orbital_operator = construct_scalar_order_parameter(settings,
        ITensor([1.0 0.0; 0.0 -1.0], orb, orb'); key=:orbital)
    solver_settings = SolverSettings(key=:interacting_chern, method=ODAMethod(
        ρ0=initial_density, filling_frac=0.5, temperature=temperature,
        max_iter=500, termwise_tol=1e-9))
    result = get_interacting_result(problem, solver_settings;
        store_order_params=OrderParameterList([orbital_operator]), logging=false)

    # 4. For this symmetry-preserving solution, Sigma = U/2 I - U*p_z/2 sigma_z.
    # Measure p_z from the solved density; the scalar reduction is checked only
    # in the optional validation code, not imposed on the HF iteration.
    weight = get_momentum_weight(grid)
    orbital_polarization = weight*real(orbital_operator(problem, result.ρ_final))
    effective_mass = bare_mass-coupling*orbital_polarization/2
    energies, _ = get_interacting_bands(problem, solver_settings)
    gap = minimum(e -> e[2], energies)-maximum(e -> e[1], energies)
    # 5. Supplying solver_settings is essential: analyze the converged HF bands.
    occupied = FixedBandSelection([1])
    # At a numerical gap closing keep the HF result, but assign no band invariant.
    chern, berry = if gap > 1e-7
        value, _ = compute_chern_number(problem, solver_settings, occupied)
        field = compute_berry_curvature(problem, solver_settings; band_selection=occupied)
        value, field
    else
        NaN, nothing
    end
    bare_chern, _ = compute_chern_number(problem, occupied)
    energy = compute_energy(problem, result)
    free_energy = compute_free_energy(problem, result; temperature)
    @show result.converged coupling orbital_polarization effective_mass gap bare_chern chern

    return (; problem, solver_settings, result, orbital_operator, coupling, bare_mass,
        temperature, num_k_points, orbital_polarization, effective_mass, gap,
        bare_chern, chern, berry, energy, free_energy)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    InteractingChernExample.main()
end

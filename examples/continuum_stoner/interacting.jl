module ContinuumStonerExample

using LinearAlgebra, ITensors, StaticArrays, BandHartreeFock
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters
using BandHartreeFock.Analysis

"""Solve a uniform two-component continuum gas with repulsive contact coupling."""
function main(; coupling=8.0, particle_density=1/(2pi), temperature=0.05,
    num_k_points=(41, 41), spacing=0.12, seed_field=0.1)
    isfinite(coupling) && coupling >= 0 || throw(ArgumentError("Use a finite, nonnegative coupling."))
    isfinite(particle_density) && particle_density > 0 || throw(ArgumentError("Use a finite, positive density."))
    isfinite(temperature) && temperature > 0 || throw(ArgumentError("Use a finite, positive temperature."))
    length(num_k_points) == 2 && all(n -> n >= 3, num_k_points) ||
        throw(ArgumentError("Use a two-dimensional momentum grid."))
    isfinite(spacing) && spacing > 0 || throw(ArgumentError("Use a finite, positive grid spacing."))
    isfinite(seed_field) || throw(ArgumentError("Use a finite seed field."))

    # 1. A continuum cutoff grid has no reciprocal lattice or periodic wrapping.
    # Units: hbar = particle mass = k_B = 1, hence epsilon(k) = |k|^2/2.
    domain = ContinuumDomain{2}()
    grid = construct_parallelogram_grid(domain, num_k_points;
        grid_basis=(SVector(spacing, 0.0), SVector(0.0, spacing)))
    spin = Index(2, "spin")
    settings = ProblemSettings(iorbs=(spin=spin,), momentum_grid=grid,
        params=(; coupling, particle_density))
    hamiltonian = build_full_tensor(settings) do k, _
        ITensor(Matrix{Float64}(I, 2, 2)*(sum(abs2, k)/2), spin, spin')
    end
    # Supply the physical Fourier coupling, without a grid-weight prefactor.
    interaction = construct_central_interaction(q -> coupling, settings)
    problem = HFProblem(; hamiltonian, interaction, settings,
        hartree_treatment=FullHartree(), momentum_structure=UniformMomentum())

    # 2. Convert density per area into a fraction of this finite grid's states.
    weight = get_momentum_weight(grid) # spacing^2/(2pi)^2
    count = get_num_gridpoints(grid)
    filling_frac = particle_density/(2count*weight)
    0 < filling_frac < 1 || throw(ArgumentError("The requested density exceeds the cutoff grid's capacity."))

    # 3. A small Zeeman splitting seeds the initial density only. The actual
    # Hamiltonian above has no magnetic field, so polarization is spontaneous.
    seed_hamiltonian = build_full_tensor(settings) do k, _
        epsilon = sum(abs2, k)/2
        ITensor(Matrix(Diagonal([epsilon-seed_field, epsilon+seed_field])), spin, spin')
    end
    seed_energies, seed_states = diagonalize_hamiltonian(problem, seed_hamiltonian)
    mu = find_μ(seed_energies, particle_density/weight; T=temperature)
    occupations = [n_F.(energies, mu, temperature) for energies in seed_energies]
    initial_density = construct_density_matrix_tensor(problem, seed_states, occupations)

    # 4. Solve at fixed total density, allowing spin populations to relax.
    spin_operator = construct_scalar_order_parameter(settings,
        ITensor([1.0 0.0; 0.0 -1.0], spin, spin'); key=:spin)
    solver_settings = SolverSettings(key=:stoner, method=ODAMethod(
        ρ0=initial_density, filling_frac=filling_frac, temperature=temperature,
        max_iter=500, termwise_tol=1e-9))
    result = get_interacting_result(problem, solver_settings;
        store_order_params=OrderParameterList([spin_operator]), logging=false)

    # 5. Operator order parameters sum over k. Apply the continuum integration
    # weight to obtain densities; compute_energy/free_energy already include it.
    density = weight*real(trace_full_tensor(settings, result.ρ_final))
    spin_density = weight*real(spin_operator(problem, result.ρ_final))
    polarization = spin_density/density
    energy = compute_energy(problem, result)
    free_energy = compute_free_energy(problem, result; temperature)
    @show result.converged coupling density polarization energy free_energy

    return (; problem, solver_settings, result, spin_operator, coupling, temperature,
        num_k_points, spacing, filling_frac, target_density=particle_density,
        density, spin_density, polarization, energy, free_energy)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    ContinuumStonerExample.main()
end

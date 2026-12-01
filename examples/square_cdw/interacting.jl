module SquareCDWExample

using ITensors, StaticArrays, BandHartreeFock
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.OrderParameters
using BandHartreeFock.Analysis

"""Solve the half-filled spinless square lattice; return the problem, cached result, and observables."""
function main(; num_k_points=(26, 26), t=1.0, V0=0.8, temperature=0.02)
    length(num_k_points) == 2 || throw(ArgumentError("Use a 2D momentum grid."))
    all(n -> n > 0 && iseven(n), num_k_points) ||
        throw(ArgumentError("The period-two CDW requires an even momentum grid."))
    length(unique(num_k_points)) == 1 || throw(ArgumentError("Use a square momentum grid."))
    isfinite(t) && t > 0 && isfinite(V0) && V0 >= 0 ||
        throw(ArgumentError("Use finite t > 0 and V0 >= 0."))
    isfinite(temperature) && temperature > 0 ||
        throw(ArgumentError("Use a finite, positive temperature."))

    # 1. Choose a momentum grid and a single spinless orbital at each k.
    domain = LatticeBZ((SVector(2pi, 0.0), SVector(0.0, 2pi)))
    grid = construct_parallelogram_grid(domain, num_k_points)
    orb = Index(1, "orb")
    settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=(; t, V0))

    # 2. Build one Hamiltonian block per k and the nearest-neighbor interaction.
    hamiltonian = build_full_tensor(settings) do k, _
        ITensor(reshape([-2t*(cos(k[1])+cos(k[2]))], 1, 1), orb, orb')
    end
    # The square-lattice Fourier potential depends on the vector q.
    interaction = construct_momentum_conserving_interaction(
        q -> 2V0*(cos(q[1])+cos(q[2])), settings)

    # 3. Allow period-two translation breaking and retain the full Hartree term.
    problem = HFProblem(; hamiltonian, interaction, settings,
        hartree_treatment=FullHartree(),
        momentum_structure=FoldedMomentum(Qs=(SVector{2,Float64}(pi, pi),), truncation_limit=1))

    # 4. Seed a small CDW and define its amplitude: n_A/B = 1/2 +/- m.
    initial_density = construct_folded_ρ0(problem; occupation=0.5, coherence=0.01)
    order_parameter = FoldedOperatorOrderParameter(m_row=(0,), m_col=(1,),
        orbital_operator=onehot(orb=>1)*onehot(orb'=>1), key=:cdw)

    # 5. Solve at fixed filling and temperature. The key identifies this cached solve.
    solver_settings = SolverSettings(key=:cdw, method=ODAMethod(
        ρ0=initial_density, filling_frac=0.5, temperature=temperature,
        max_iter=500, termwise_tol=1e-9))
    result = get_interacting_result(problem, solver_settings;
        store_order_params=OrderParameterList([order_parameter]), logging=false)

    # 6. Evaluate observables. Further accessors reuse the result cached above.
    amplitude = real(order_parameter(problem, result.ρ_final))
    energy = compute_energy(problem, result)
    free_energy = compute_free_energy(problem, result; temperature)
    bands, _ = get_interacting_bands(problem, solver_settings)
    gap = minimum(e -> e[2], bands)-maximum(e -> e[1], bands)
    @show result.converged result.n_iter amplitude energy free_energy gap

    return (; problem, solver_settings, result, order_parameter, temperature,
        amplitude, energy, free_energy, gap)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    SquareCDWExample.main()
end
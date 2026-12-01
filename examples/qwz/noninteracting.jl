module QWZChernExample

using ITensors, StaticArrays, BandHartreeFock
using BandHartreeFock.Utils
using BandHartreeFock.Analysis

include("model.jl")
using .QWZModel: construct_hamiltonian

"""Compute the occupied-band topology of a gapped Qi–Wu–Zhang insulator."""
function main(; mass=-1.0, num_k_points=(31, 31))
    isfinite(mass) || throw(ArgumentError("Use a finite mass."))
    minimum(abs, (mass+2, mass, mass-2)) > 1e-10 ||
        throw(ArgumentError("The band gap closes at mass = -2, 0, 2; a band Chern number is undefined there."))
    length(num_k_points) == 2 && all(n -> n >= 5, num_k_points) ||
        throw(ArgumentError("Use a two-dimensional grid with at least five points per direction."))

    # 1. Use a periodic full Brillouin zone and two orbitals per unit cell.
    domain = LatticeBZ((SVector(2pi, 0.0), SVector(0.0, 2pi)))
    grid = construct_parallelogram_grid(domain, num_k_points)
    orb = Index(2, "orb")
    settings = ProblemSettings(iorbs=(orb=orb,), momentum_grid=grid, params=(; mass))

    # 2. h(k) = sin(kx) sigma_x + sin(ky) sigma_y
    #           + [mass + cos(kx) + cos(ky)] sigma_z.
    hamiltonian = construct_hamiltonian(settings, mass)
    problem = HFProblem(; hamiltonian, interaction=NoInteraction(), settings,
        hartree_treatment=NoHartree(), momentum_structure=UniformMomentum())

    # 3. At half filling the lower band is occupied. No HF iteration is needed.
    energies, _ = get_noninteracting_bands(problem)
    gap = minimum(e -> e[2]-e[1], energies)
    occupied = FixedBandSelection([1])
    chern, flux_matrix = compute_chern_number(problem, occupied)
    berry = compute_berry_curvature(problem; band_selection=occupied)
    # berry.values are plaquette fluxes divided by 2pi; their sum is the Chern number.
    @show mass gap chern

    return (; problem, mass, num_k_points, gap, chern, flux_matrix, berry)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    QWZChernExample.main()
end

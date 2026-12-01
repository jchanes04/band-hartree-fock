"""
    compute_berry_curvature(problem, [solver_settings];
        band_selection = FixedBandSelection([1]), unfolded = false)

Compute the gauge-invariant local Berry flux divided by `2π` for a selected
band multiplet. Uses the noninteracting spectrum unless `solver_settings` is
provided. Returns `(; points, values, matrix, bands)` without creating a plot.

For an unreduced parallelogram grid, `matrix[ik2, ik1]` contains plaquette
fluxes, wrapping edges when `grid.wrap_edges` is true; `points` anchors each
plaquette at its first vertex. Otherwise, `matrix` is `nothing` and `points`
contains triangle centroids. Values are integrated local fluxes, not flux
densities per unit momentum area. Missing bands or singular overlaps give `NaN`.

Folded problems default to the RBZ, with local fold bases aligned by Q offsets.
With `unfolded = true`, the bare spectrum uses the original orbital bands and
an interacting spectrum uses normalized local fold components. These component
fluxes and open RBZ triangulations do not define a periodic Chern invariant.
"""
function compute_berry_curvature end

"""
    compute_chern_number(problem, [solver_settings], [bands = FixedBandSelection([1])])

Return `(flux, field_matrix)` for a 2D uniform-momentum parallelogram grid.
Uses the same local flux computation as [`compute_berry_curvature`](@ref),
with `field_matrix[ik1, ik2]` preserving the Chern API's matrix orientation.
`flux` is the unrounded sum of local fluxes divided by `2π`; it is a Chern
number on a periodic grid, and a partial flux on an open grid. A singular
overlap yields `NaN` in the affected plaquettes and the total.
"""
function compute_chern_number end

"""
    compute_energy(problem, density)
    compute_energy(problem, result::HFResult)
    compute_energy(problem, solver_settings::SolverSettings)

Evaluate the Hartree–Fock energy of a density, a result's final density, or a
cached/newly solved state. Returns a real scalar in energy per unit cell for
`LatticeBZ`, or energy per spatial volume for `ContinuumDomain`.

With momentum weight `w` and `delta = density - reference_density`, the functional is
`w * (Tr(H0 * delta) + Tr(delta * (Hartree(delta) - Fock(delta))) / 2)`.
An absent reference means `delta = density`. This is the solver's reference
convention: the energy is zero at the reference, and its derivative is the
mean-field Hamiltonian. Compare solutions using the same problem/reference.
The factor `1/2` avoids counting each interaction twice; summing occupied
mean-field band energies does not give this energy.

Uniform and folded problems are supported. An original-grid `FullTensor` is
automatically folded when the problem uses `FoldedMomentum`. Densities must
be finite, Hermitian, and use the problem's indices and block layout. No
convergence requirement is imposed, so trial and unconverged states can be
evaluated. The input density is not mutated. Energies are recomputed from the
current density; the `HFResult.energies` history field is not used.
"""
function compute_energy end

"""
    compute_free_energy(problem, density; temperature)
    compute_free_energy(problem, result::HFResult; temperature)
    compute_free_energy(problem, solver_settings::SolverSettings; temperature)

Evaluate the Helmholtz free energy `F = E - temperature * S`, using the energy
and normalization of [`compute_energy`](@ref). The fermionic entropy is
`S = -w * Tr(rho * log(rho) + (1-rho) * log(1-rho))` for the **full density**,
even when the energy uses reference-density subtraction. Occupations must lie
in `[0,1]` within the solver's numerical tolerance.

Supply a finite, nonnegative temperature explicitly, in the Hamiltonian's
energy units (`k_B = 1`). The temperature is not inferred from solver settings
or an annealing schedule. This evaluates the supplied state at that temperature;
it does not change its occupations or rerun a cached solve. No chemical-potential
term is included.
"""
function compute_free_energy end

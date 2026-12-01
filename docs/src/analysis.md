# Analysis

Berry curvature and Chern-number computations live in `BandHartreeFock.Analysis`
and return numeric data independently of plotting:

```julia
using BandHartreeFock.Analysis

bands = FixedBandSelection([1])
field = compute_berry_curvature(problem; band_selection = bands)
chern, flux_matrix = compute_chern_number(problem, bands)

# Use a cached or newly solved interacting spectrum:
field = compute_berry_curvature(problem, solver_settings; band_selection = bands)
chern, flux_matrix = compute_chern_number(problem, solver_settings, bands)
```

Curvature values are local fluxes divided by `2π`. Chern computation supports
2D uniform-momentum parallelogram grids; its total is a topological invariant
on periodic grids, and a partial flux on open grids. Curvature also supports
triangular grids and folded RBZ or unfolded component data. Singular overlaps
and missing local bands produce `NaN`.

Curvature matrices use `[ik2, ik1]` for heatmaps. Chern matrices retain their
existing `[ik1, ik2]` convention. Both plotting functions consume curvature
data from this analysis API.

## Energy and free energy

Evaluate a trial density, a solver result, or a cached/newly solved state:

```julia
using BandHartreeFock.Analysis

energy = compute_energy(problem, rho)
energy = compute_energy(problem, result)
energy = compute_energy(problem, solver_settings)
free_energy = compute_free_energy(problem, solver_settings; temperature=0.01)
```

The energy includes the bare Hamiltonian and half the Hartree-minus-Fock
interaction contribution, with the grid's physical integration weight. Results
are energy per unit cell for lattice problems and energy per spatial volume
for continuum problems. Original-grid densities can also be supplied to folded
problems; they are folded automatically.

With `reference_density`, the energy functional uses `delta = rho-reference`
and is zero at the reference, consistently with the solver's mean field.
The free energy subtracts the entropy of the **full density**, using the
explicit temperature in energy units (`k_B=1`). It is the Helmholtz free
energy; no chemical-potential term is included. Neither function requires a
converged state, so both can be used to compare trial states or inspect a
stored density trace. They do not populate `HFResult.energies`.

```@autodocs
Modules = [BandHartreeFock.Analysis]
Order = [:function, :type]
```

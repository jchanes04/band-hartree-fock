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

```@autodocs
Modules = [BandHartreeFock.Analysis]
Order = [:function, :type]
```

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

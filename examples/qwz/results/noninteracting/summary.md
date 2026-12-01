# Qi–Wu–Zhang topological transitions

Generated with Julia 1.12.3. Periodic grid: `(31, 31)`; occupied band: 1.

![Qi–Wu–Zhang topological transitions](topology.png)

| Mass | Chern | Expected Chern | Analytic curvature integral | Sampled gap | Infinite-grid gap |
| --: | --: | --: | --: | --: | --: |
| -3 | -1.37639466e-16 | -0 | 6.87675305e-10 | 2 | 2 |
| -2.5 | 1.36311318e-16 | -0 | 5.76019994e-06 | 1 | 1 |
| -1.5 | -1 | -1 | -1 | 1 | 1 |
| -1 | -1 | -1 | -1 | 2 | 2 |
| -0.5 | -1 | -1 | -1.00000925 | 1.01020924 | 1 |
| 0.5 | 1 | 1 | 0.999990745 | 1.03032428 | 1 |
| 1 | 1 | 1 | 0.999999998 | 2.00005265 | 2 |
| 1.5 | 1 | 1 | 0.999999998 | 1.02041952 | 1 |
| 2.5 | -6.9388939e-18 | -0 | 5.70865932e-06 | 1.05988057 | 1 |
| 3 | -3.03576608e-18 | -0 | 6.8759216e-10 | 2.04068426 | 2 |

- PASS: Chern numbers match the Dirac-mass phase diagram
- PASS: Analytic Berry-curvature integral matches each Chern number
- PASS: Berry plaquette fluxes sum to the Chern number
- PASS: Chern and Berry matrices have the documented orientations
- PASS: Both bands together have zero Chern number
- PASS: Sampled gaps match the analytic dispersion
- PASS: Gapless transition masses are rejected

The invariant changes at gap closings m=-2, 0, 2. No Chern number is assigned at a closing.

Curvature colors show Omega = 2pi times the plaquette flux divided by its area. The API itself returns flux/(2pi), not curvature per area.

Sampled and infinite-grid gaps can differ because a finite grid may miss the minimum. These are noninteracting band-topology checks, with no HF iteration.

See the [example description](../../README.md) for conventions and reference equations.

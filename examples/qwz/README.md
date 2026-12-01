# Qi–Wu–Zhang Chern insulator

The two entry points share the bare Hamiltonian builder in [model.jl](model.jl).
Each keeps its problem construction and analysis visible; plotting and scalar
reference calculations live separately in `examples/support/`.

- [noninteracting.jl](noninteracting.jl) analyzes a chosen bare mass, using
  `NoInteraction()`, band diagonalization, Chern numbers, and Berry curvature.
- [interacting.jl](interacting.jl) keeps the bare mass fixed and adds interorbital
  repulsion. A self-consistent HF calculation determines the change in topology.

```sh
julia --project=. examples/qwz/noninteracting.jl
julia --project=. examples/qwz/interacting.jl
```

The Bloch Hamiltonian, with hopping/energy scale one, is

\[
h(k)=\sin k_x\,\sigma_x+\sin k_y\,\sigma_y
 +(m+\cos k_x+\cos k_y)\sigma_z.
\]

At half filling the lower band is occupied. The bands are `+/- |d(k)|`.
Their gap closes at `m=-2,0,2`; the noninteracting entry point rejects these masses
because the occupied-band Chern number is undefined at a closing. With the
library's positively oriented overlap-product convention,

\[
C=-\frac{1}{2}\left[\operatorname{sgn}(m+2)
 +\operatorname{sgn}(m-2)-2\operatorname{sgn}(m)\right].
\]

Thus the phases are `C=0,-1,+1,0` as mass increases through the three
closings. Reversing an axis or the sign convention for Berry curvature reverses
the signs, so comparisons must use the explicit Hamiltonian and orientation.
The default sweep stays away from the closings; refine the grid as the gap
becomes small.

## Noninteracting mass sweep

The optional [illustration code](../support/topology_illustrations.jl) compares
the library's Chern numbers and sampled gaps across ten gapped masses with
these predictions. It also integrates the analytic Berry curvature

\[
\Omega_-(k)=-\frac{\cos k_x+\cos k_y+m\cos k_x\cos k_y}
 {2|d(k)|^3}
\]

over the same finite grid, checks that Berry plaquette fluxes sum to the Chern
number, and verifies that selecting both bands gives zero total Chern number.
The exact infinite-grid gap is `2min(abs(m+2),abs(m),abs(m-2))`; finite grids
can miss its minimum. Curvature values returned by the API are **plaquette
fluxes divided by 2pi**. The plotted curvature per momentum area converts
those values using the plaquette area.

```julia
include("examples/qwz/noninteracting.jl")
example = QWZChernExample.main(; mass=1.0)
include("examples/support/topology_illustrations.jl")
report = TopologyIllustrations.write_illustrations(example;
    solve=QWZChernExample.main, output_dir=mktempdir())
```

![Chern transition and Berry curvature](results/noninteracting/topology.png)

See [noninteracting results and checks](results/noninteracting/summary.md).

## Interaction-driven transition

Add an on-site repulsion `U*n_1*n_2` between the two orbital states, with
`FullHartree()` and uniform momentum structure. The bare mass remains `m=-1`.
The general HF solver determines the density matrix; no effective mass is
inserted by hand. For the resulting symmetry-preserving state, the average
interorbital coherence vanishes and

\[
\Sigma=\frac{U}{2}I-\frac{Up_z}{2}\sigma_z,\qquad
p_z=\langle n_1-n_2\rangle,\qquad m_{\mathrm{eff}}=m-Up_z/2.
\]

At half filling, the constant shift is absorbed into the chemical potential.
Increasing repulsion reinforces the orbital imbalance and drives the effective
mass through `-2`: the HF gap closes and reopens, changing `C=-1` to `C=0`.
The bare bands keep `C=-1` throughout. Chern and Berry calls receive
`solver_settings` to analyze the **interacting** bands. At a closing the example
returns `NaN` for the undefined invariant and `nothing` for Berry data.
The reported invariant characterizes the lower HF band; the energy and density
use finite-temperature occupations.

The default `U=3`, `T=0.02`, `31 x 31` calculation gives `p_z≈0.876281`,
`m_eff≈-2.314422`, gap `≈0.628843`, and `C≈0`.

The optional [interacting illustration code](../support/interacting_topology_illustrations.jl)
checks the tensor HF solution against an independent scalar equation on the
same grid. Writing `R_k=|d(k;m_eff)|`, this reference solves

\[
p_z=-\frac{1}{N_k}\sum_k\frac{m_{\mathrm{eff}}+\cos k_x+\cos k_y}{R_k}
\tanh\frac{R_k}{2T},\qquad m_{\mathrm{eff}}=m-Up_z/2.
\]

It also checks the local self-energy, band energies, half filling, interaction
energy `U*(1-p_z^2)/4`, entropy, and the invariant on either side of the closing.
Odd grids include `k=0`, where this transition closes the gap. Refine the grid
near a small gap before interpreting detailed curvature or a phase boundary.

```julia
include("examples/qwz/interacting.jl")
example = InteractingChernExample.main(; coupling=3.0)
include("examples/support/interacting_topology_illustrations.jl")
report = InteractingTopologyIllustrations.write_illustrations(example;
    solve=InteractingChernExample.main, output_dir=mktempdir())
```

![Interaction-driven Chern transition](results/interacting/topology.png)

See [interacting results and checks](results/interacting/summary.md). This is a
uniform HF toy model: the scalar reduction validates this special case without
replacing the library's general solver. The results do not establish an exact
many-body phase boundary or exclude competing orders.

Model reference: [Qi, Wu, and Zhang, PRB 74, 085308 (2006)](https://arxiv.org/abs/cond-mat/0505308).
Discrete invariant: [Fukui, Hatsugai, and Suzuki, JPSJ 74, 1674 (2005)](https://arxiv.org/abs/cond-mat/0503172).

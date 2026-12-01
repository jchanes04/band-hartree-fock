# Examples

Each standalone file shows the library workflow directly. Optional support
code adds illustrative figures, ordinary Julia reference calculations, and
saved numerical reports.

| Model | Physics and library features | Standalone example |
| :-- | :-- | :-- |
| Spinless chain | Period-two CDW, folding, ODA, energy comparison | [chain_cdw/interacting.jl](chain_cdw/interacting.jl) |
| Spinless square lattice | Checkerboard CDW and vector-dependent interactions | [square_cdw/interacting.jl](square_cdw/interacting.jl) |
| Qi–Wu–Zhang insulator | Mass-driven and interaction-driven topological transitions, Chern number, Berry curvature | [qwz/noninteracting.jl](qwz/noninteracting.jl), [qwz/interacting.jl](qwz/interacting.jl) |
| Continuum Stoner gas | Continuum integration weights, fixed physical density, spin polarization | [continuum_stoner/interacting.jl](continuum_stoner/interacting.jl) |

## CDW model conventions

The first two examples solve the half-filled **spinless** nearest-neighbor model

\[
H=-t\sum_{\langle ij\rangle}(c_i^\dagger c_j+\mathrm{h.c.})
  +V_0\sum_{\langle ij\rangle}n_i n_j
\]

on a chain and a square lattice. Each bond is counted once, the lattice spacing
is one, and energies are in units with `t=1`. Both use `FullHartree()` and no
reference-density subtraction, so the reported energies include the uniform
Hartree contribution. The Fourier potentials are `2V0*cos(q)` in 1D and
`2V0*(cos(qx)+cos(qy))` in 2D. The latter requires the vector-dependent
interaction constructor.

## Library usage

Start with a standalone file from the table above. Model construction,
solver settings where needed, and the relevant analysis calls are visible
in that file. The interacting examples also show initial densities and energy
evaluation; the noninteracting Chern insulator directly analyzes its bands.

Run any from the repository root, after instantiating the package environment:

```sh
julia --project=. examples/chain_cdw/interacting.jl
julia --project=. examples/square_cdw/interacting.jl
julia --project=. examples/qwz/noninteracting.jl
julia --project=. examples/qwz/interacting.jl
julia --project=. examples/continuum_stoner/interacting.jl
```

These entry points print the final observables. They can also be included in a
Julia session to inspect the returned problem and result:

```julia
include("examples/chain_cdw/interacting.jl")
example = ChainCDWExample.main(; num_k_points=(258,), V0=3.0)
example.result.converged
example.energy
example.amplitude
```

The modules keep the examples' names separate when several are included in
one session. The QWZ entry points share a small [Hamiltonian builder](qwz/model.jl).
The `main` functions have no dependencies on plotting or validation support files.

## Figures and validation

The optional [runner](run_examples.jl) runs all examples and passes the
returned solutions to the presentation utilities:

```sh
julia --project=. examples/run_examples.jl
```

It saves a figure, a numerical summary in Markdown and CSV, and the plotted
band, Berry-flux, or occupation samples in CSV in each example's `results/`
directory. QWZ uses separate `noninteracting/` and `interacting/` result folders.
The runner uses a noninteractive GR backend and does not need a graphical display. Running it
again overwrites these generated files. Compilation can dominate the first run.

The support files have separate responsibilities:

| File | Purpose |
| :-- | :-- |
| [support/illustrations.jl](support/illustrations.jl) | Figure styling, density reconstruction, CSV export, and Markdown reports. |
| [support/validation.jl](support/validation.jl) | Uniform-state comparison, additional measurements, independent scalar HF equations, and physics checks. |
| [support/topology_illustrations.jl](support/topology_illustrations.jl) | Mass sweep, analytic topology checks, and Berry-curvature plots. |
| [support/interacting_topology_illustrations.jl](support/interacting_topology_illustrations.jl) | Repulsion sweep, scalar HF reference, and interacting Berry-curvature plots. |
| [support/continuum_illustrations.jl](support/continuum_illustrations.jl) | Spin-polarization comparisons, continuum checks, and occupation plots. |
| [support/artifacts.jl](support/artifacts.jl) | CSV and Markdown output shared by the new illustration modules. |

To add these extras to an individual solution:

```julia
include("examples/support/illustrations.jl")
comparison = CDWIllustrations.write_illustrations(example;
    output_dir=mktempdir(), title="Chain CDW")
```

This reuses the CDW solution returned by `main`; the supplementary validation
also solves a uniform control state.

## 1D chain

The chain uses `Q=pi`, `V0/t=3`, `T/t=0.02`, and 130 full-BZ points. A small
initial fold coherence selects one of the two translated period-two patterns.
The final state has alternating densities and a gap at half filling, and its
free energy is below that of the translation-invariant Hartree–Fock solution.

![Chain bands and alternating density](chain_cdw/results/cdw.png)

See the [computed results and physics checks](chain_cdw/results/summary.md).

## Square lattice

The square lattice uses `Q=(pi,pi)`, `V0/t=0.8`, `T/t=0.02`, and a `26 x 26`
full-BZ grid. The density alternates between the two checkerboard sublattices.
The band plot follows the diagonal `kx=ky` inside the reduced zone. The uniform
control uses the same interaction, filling, temperature, and grid.

![Square-lattice bands and checkerboard density](square_cdw/results/cdw.png)

See the [computed results and physics checks](square_cdw/results/summary.md).

## Chern-insulator transitions

The [Qi–Wu–Zhang examples](qwz/README.md) share a two-band lattice Hamiltonian.
The noninteracting example changes its mass. Its lower-band Chern number passes
through `0,-1,+1,0` across three band-gap closings. The optional mass sweep checks
the Chern number against the analytic phase diagram and integrates an independent
analytic Berry curvature. Exactly gapless masses are excluded from the band-invariant calculation.

The interacting example holds the bare mass fixed and adds interorbital repulsion.
Self-consistent HF orbital polarization drives a `C=-1` to `C=0` transition while
the bare bands remain topological. Its supplementary scalar HF reference checks
the mass renormalization, energies, and gap closing.

![Interaction-driven Chern transition](qwz/results/interacting/topology.png)

See [noninteracting results](qwz/results/noninteracting/summary.md) and
[interacting results](qwz/results/interacting/summary.md).

## Continuum spin polarization

The [continuum Stoner example](continuum_stoner/README.md) uses two spin states,
quadratic dispersion, and a repulsive contact coupling. It demonstrates the
conversion from physical density to solver filling on an open cutoff grid.
Weak coupling preserves spin balance; strong coupling favors a polarized HF
state with lower free energy. The optional checks include exact contact-energy
identities and an approximate infinite-cutoff DOS benchmark.

![Continuum spin polarization](continuum_stoner/results/stoner.png)

See [numerical results](continuum_stoner/results/summary.md).

## CDW validation reference

The CDW examples use the current block-tensor builder, `FoldedMomentum`, ODA,
cached result/band accessors, a folded order parameter, and the energy analysis
API. Both the ordered and uniform states are solved at a fixed filling of 1/2
and explicit temperature. Their free energies are evaluated with
`compute_free_energy`, including entropy and the interaction double-counting
correction. The uniform control is symmetry constrained by its initial density;
it is a stationary comparison state and need not be stable to CDW perturbations.

For dimension `D`, write the two sublattice densities as `n_A/B=1/2 +/- m` and
the real nearest-neighbor bond expectation as `chi=<c_i^dagger c_(i+e)>`.
Within this isotropic two-sublattice Hartree–Fock ansatz, define

\[
\gamma_k=\sum_{a=1}^D\cos k_a,\qquad
\Delta=2D V_0 m,\qquad
E_k=\sqrt{[2(t+V_0\chi)\gamma_k]^2+\Delta^2}.
\]

The bands are `mu +/- E_k`, with the uniform Hartree shift `mu=D*V0`. At the
Fermi surface the CDW gap is `2|Delta|`. The default grids include points with
`gamma_k=0`, so this gap can be checked without interpolation. The scalar
self-consistency equations are

\[
m=\frac{1}{N}\sum_k\frac{\Delta}{2E_k}\tanh\frac{E_k}{2T},\qquad
\chi=\frac{t+V_0\chi}{DN}\sum_k
  \frac{\gamma_k^2}{E_k}\tanh\frac{E_k}{2T},
\]

where the sums cover the **full** original BZ. The corresponding energy per
site is

\[
E/N=-2Dt\chi+D V_0(1/4-m^2-\chi^2).
\]

[support/validation.jl](support/validation.jl) solves these scalar equations independently of the tensor
Hartree/Fock kernels on the same finite grid. It checks the filling, order
parameter, bond expectation, energy, free energy, sampled gap, solver convergence,
and free-energy preference. A failed check stops the run with an error.

These checks establish agreement with the expected **Hartree–Fock** physics in
the chosen ansatz. They do not establish an exact many-body phase boundary or
rule out other competing orders. The figures reconstruct the site densities
from the computed filling and CDW amplitude; the band curves use computed
eigenvalues, with the Hartree shift removed.


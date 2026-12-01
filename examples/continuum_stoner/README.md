# Continuum Stoner model

[interacting.jl](interacting.jl) is a self-contained example of a two-component
continuum gas, spin symmetry breaking, physical density normalization, and HF
energy/free-energy analysis. It solves a uniform state using ODA, without a
reciprocal lattice or momentum folding.

```sh
julia --project=. examples/continuum_stoner/interacting.jl
```

The kinetic dispersion is `epsilon(k)=|k|^2/2`, with `hbar=particle mass=k_B=1`.
The interaction is a repulsive, momentum-independent Fourier coupling `g`.
`FullHartree()` and Fock exchange together cancel the same-spin contact
interaction, leaving

\[
\Sigma_\uparrow=g n_\downarrow,\qquad
\Sigma_\downarrow=g n_\uparrow,\qquad
E_{\rm int}/A=g n_\uparrow n_\downarrow.
\]

The example uses a `41 x 41` open momentum grid of spacing `0.12`. Its weight
is `w=spacing^2/(2pi)^2`. To keep the physical particle density `n` fixed,
the solver's filling fraction is **`n/(2 Nk w)`**, rather than a fixed fraction
of the cutoff grid independent of resolution. The default density is
`n=1/(2pi)` and the temperature is `0.05`. Changing the grid requires computing
this fraction again, as the standalone file demonstrates.

A small Zeeman splitting prepares the initial density. It is absent from the
actual Hamiltonian. The solver can therefore restore spin balance at weak
coupling or retain spontaneous polarization at strong coupling. Spin populations
are allowed to relax while their sum stays fixed.

For the infinite-cutoff, zero-temperature HF model, with
`p=(n_up-n_down)/n`, the energy density is

\[
E/A=\frac{\pi n^2}{2}(1+p^2)+\frac{g n^2}{4}(1-p^2).
\]

Its minimum is unpolarized below `g_c=2pi` and fully polarized above it;
at `g_c` this zero-temperature functional is degenerate in `p`. The optional
illustrations show finite-temperature results at `g=0,4,8`, on either side of
this guide. They are representative regimes rather than a measurement of the
finite-temperature critical coupling.

The [validation and illustration code](../support/continuum_illustrations.jl)
checks the opposite-spin spectral shifts, the contact interaction energy,
entropy, particle density, stationary Fermi occupations, and negligible cutoff
occupation. A spin-balanced solution at `g=8` is also computed on the same grid
to verify the free-energy preference for polarization. An additional continuum
DOS benchmark uses

\[
n_\sigma=\frac{T}{2\pi}\log\left(1+
 \exp[(\mu-\Sigma_\sigma)/T]\right).
\]

This last benchmark is approximate on the finite grid; the contact energy and
spectrum identities are exact on that grid. Further grid refinement is useful
for quantitative work close to the transition.

```julia
include("examples/continuum_stoner/interacting.jl")
example = ContinuumStonerExample.main(; coupling=4.0)
include("examples/support/continuum_illustrations.jl")
report = ContinuumIllustrations.write_illustrations(example;
    solve=ContinuumStonerExample.main, output_dir=mktempdir())
```

![Polarization, free energy, and momentum occupations](results/stoner.png)

See [numerical results and checks](results/summary.md). This is a uniform
bare-contact-coupling HF toy model: `g` is not a renormalized 2D scattering
parameter, and the calculation does not establish the exact many-body phase.

For broader physical context, see [Trappe et al., *Phase Transitions of Repulsive
Two-Component Fermi Gases in Two Dimensions* (2021)](https://arxiv.org/abs/2106.01068),
which studies more realistic settings and corrections beyond this simple model.

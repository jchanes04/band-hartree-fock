# BandHartreeFock.jl

BandHartreeFock is a Julia library for self-consistent Hartree–Fock calculations
of lattice and continuum models in momentum space. It connects user-defined
Hamiltonians and interactions to solvers, observables, and plots, with
[ITensors.jl](https://docs.itensor.org/ITensors/stable/) indices representing
spin, orbital, sublattice, and other internal degrees of freedom.

The library supports uniform states and translation-symmetry breaking specified
by ordering vectors. It is a research project under development; the API may
change as it evolves.

## Functionality

- **Model construction:** lattice Brillouin zones and continuum cutoff domains,
  parallelogram and triangular momentum grids, and momentum- or orbital-dependent
  density–density interactions.
- **Hartree–Fock solvers:** self-consistent iteration, optimal damping (ODA), and
  DIIS, with fixed filling or chemical potential and finite-temperature occupations.
  Hartree terms can be retained, omitted, or treated with a neutralizing background.
- **Ordered states:** uniform momentum structure or folded momentum sectors for
  prescribed ordering vectors, with custom order parameters and convergence traces.
- **Analysis and visualization:** noninteracting and HF bands, energies and free
  energies, Berry curvature, and Chern numbers for 2D periodic uniform-momentum
  parallelogram grids. Plotting helpers cover bands, occupations, and solver traces.

Results are cached within each `HFProblem`, so subsequent analysis and plotting
calls can reuse a solved state.

## Getting started

Use Julia 1.11 or later. Clone the repository, then run these commands from its root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/qwz/interacting.jl
```

The second command solves an interaction-driven topological transition in a
two-orbital Qi–Wu–Zhang model and prints its convergence, orbital polarization,
band gap, and Chern number.

To inspect the solution interactively, start `julia --project=.` from the
repository root:

```julia
using BandHartreeFock.HartreeFock
using BandHartreeFock.Analysis

include("examples/qwz/interacting.jl")
example = InteractingChernExample.main(; coupling=3.0)
problem, solver_settings = example.problem, example.solver_settings

result = get_interacting_result(problem, solver_settings) # Reuses the cached solve
result.converged
density = result.ρ_final
energy = compute_energy(problem, result)
free_energy = compute_free_energy(problem, result; temperature=example.temperature)
chern, flux = compute_chern_number(problem, solver_settings, FixedBandSelection([1]))
```

The [example source](examples/qwz/interacting.jl) shows the model construction
and solver settings. For a new model, define the momentum grid and internal
indices in `ProblemSettings`, build the Hamiltonian and interaction, and combine
them in an `HFProblem`. Choose the initial density and solver through
`SolverSettings`, then use the `get_` accessors and analysis functions above.
Use a distinct solver key for each cached calculation on the same problem.

## Examples

| Model | Illustrates |
| :-- | :-- |
| [1D chain](examples/chain_cdw/interacting.jl) | Period-two charge-density wave, momentum folding, and energy comparison |
| [Square lattice](examples/square_cdw/interacting.jl) | Checkerboard charge order with a vector-dependent interaction |
| [Qi–Wu–Zhang insulator](examples/qwz/README.md) | Mass-driven and interaction-driven topological transitions, Chern numbers, and Berry curvature |
| [Continuum Stoner gas](examples/continuum_stoner/README.md) | Fixed physical density, continuum integration weights, and spin polarization |

Each example separates library usage from optional plotting and reference
calculations. The [examples guide](examples/README.md) includes saved figures,
numerical results, and physics checks. Regenerate them with:

```sh
julia --project=. examples/run_examples.jl
```

## Documentation and tests

API documentation lives in [docs/src](docs/src), including
[interactions](docs/src/interactions.md) and [analysis](docs/src/analysis.md).
To build the HTML documentation locally:

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` after the build. Run the test suite with:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

Released under the [MIT license](LICENSE).

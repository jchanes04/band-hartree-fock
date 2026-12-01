# Tests

Run the suite from the repository root with Julia 1.11 or later:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite uses small deterministic problems and representative cases across the
public API. Each group covers a main part of the library:

| File | Main behaviors |
| :-- | :-- |
| `models.jl` | Momentum grids and weights, block construction, eigensystems, occupations, folding, and cache separation |
| `interactions.jl` | Direct Hartree/exchange references, orbital dependence, continuum normalization, and reference subtraction |
| `hf_formulas.jl` | Four analytic toy-model references for Hartree/exchange fields, energies, and single HF updates across uniform, orbital-dependent, periodic folded, and open folded paths |
| `solvers.jl` | SCF/ODA/DIIS self-consistency, fixed filling/chemical potential, admissible densities, initialization, and result caching |
| `analysis.jl` | Analytic energy/free-energy checks, Chern phases, Berry flux, gauge invariance, and interacting topology |
| `observables_io.jl` | A CDW workflow, order parameters and traces, symmetry projection, density persistence, and preloading |
| `plotting.jl` | Representative band/occupation/curvature plots, folded and triangular data, and headless PNG output |

`helpers.jl` supplies small fixtures and direct momentum-conservation sums
independent of the optimized interaction kernels. Tests compare physical results
and public behavior rather than buffer layouts, exact solver trajectories, or
every combination of plotting options.

The formula benchmarks use at most one SCF iteration each; their reference
densities use analytic spectral projectors or a small matrix exponential rather
than the library's eigensolver and density reconstruction.

Larger physical demonstrations and their validation remain in `examples/`.
Performance and production-size numerical stress runs live in
`scripts/performance/` and run directly, separately from `Pkg.test()`.
CI runs this suite on Julia 1.11 and the latest stable Julia 1.x release.

# API

Import solver methods and accessors with `using BandHartreeFock.HartreeFock`.
For an existing `problem`, a minimal solve is:

```julia
solver_settings = SolverSettings(key=:hf, method=ODAMethod(
    filling_frac=0.5, temperature=0.02, max_iter=500))
result = get_interacting_result(problem, solver_settings)
result.converged
rho = result.ρ_final
```

`NaiveSCF` and `DIISMethod` are also available. Use exactly one of
`filling_frac` or `μ`; `ρ0` is optional and defaults to the noninteracting
thermal density. Order-parameter constructors and `OrderParameterList` live
in `BandHartreeFock.OrderParameters`.

Hermitian Hamiltonians use LAPACK's divide-and-conquer eigensolver to retain
eigenvector orthogonality in large blocks with clustered energies. Thermal
densities are reconstructed as `W*W'`, with `W = U*sqrt(occupations)`, using
Hermitian BLAS multiplication for complex buffers. This produces explicitly
Hermitian blocks without an additional density eigensolve, clipping occupations,
or modifying the particle-count target. ODA and SCF use convex endpoint weights
for density mixing. These measures reduce numerical occupation overshoot;
the existing `1e-10` occupation tolerance and validation failures still apply.

ODA and DIIS validation errors include the density's role and, for occupation
failures, its block number, dimension, and full eigenvalue range. Occupations
use a tolerance of `1e-10`. DIIS preload labels refer to positions in the supplied
history. Pass `validate_densities=true` to `run_DIIS` or `get_interacting_result`
to also validate every accepted update when `projection=identity`. This costs
one density eigensolve per accepted update and defaults to `false`.

Pass `failure_snapshot="failure.jld2"` to `run_ODA`, `run_DIIS`, or their
`get_interacting_result` wrappers to save a validation failure. The file contains
numeric input and offending density blocks with row dimensions and tags,
momentum points and folding maps, the current temperature and iteration, solver
options, and the error context. Internal ODA proposal and line-search failures
save the actual proposal or trial. Use a distinct path for each sweep attempt;
the supplied path is overwritten on failure. Snapshot write errors are warned
about without replacing the validation error.

Load snapshots with `JLD2.load`. To replay on the same problem, build each ITensor
from its numeric matrix reshaped to the saved row dimensions and the matching
problem indices (in saved tag order), then wrap the blocks in `FullTensor` or
`FullFoldedTensor`. Recreate the problem's Hamiltonian and interaction separately.
Function-valued options are saved as descriptions; supply the original projection
or temperature schedule when replaying. Snapshots cover density validations,
and do not intercept unrelated solver errors. Cached results do not rerun checks.

```@autodocs
Modules = [BandHartreeFock.HartreeFock]
Order = [:function, :type, :constant, :module, :macro]
```

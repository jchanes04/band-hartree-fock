# Hartree–Fock benchmarks

These optional benchmarks use a self-contained synthetic central-interaction
model with 20 triangular layers (1,261 momentum points), 16 states per momentum,
uniform momentum structure, full Hartree treatment, half filling, and temperature
0.03. They require only the repository's Julia project, with no external model files.

Run from the repository root:

```sh
julia --project=. scripts/performance/general_benchmark.jl
julia --project=. scripts/performance/oda_benchmark.jl
julia --project=. scripts/performance/diis_benchmark.jl
julia --project=. scripts/performance/scf_benchmark.jl
```

For a standalone density-stability comparison (Julia standard libraries only):

```sh
julia --startup-file=no scripts/performance/density_stability.jl
```

This compares MRRR with a general density product against divide-and-conquer
with a Hermitian Gram product on evenly spaced and clustered spectra up to
884 states. It reports the minimum of three warmed eigen/reconstruction timings,
eigenvector orthogonality, density occupation bounds, and particle-count error.
The diagnostic eigensolves and matrix checks are outside the timed operations.
BLAS uses one thread for reproducibility. Timings depend on spectrum and backend;
this is not a guarantee of solver speedup on every model.

Run the correctness suite followed by all four benchmarks:

```sh
julia --project=. test/runtests.jl --benchmark
```

Use `--general-benchmark`, `--oda-benchmark`, `--diis-benchmark`, or
`--scf-benchmark` to select individual groups. The previous `--scf-diis-benchmark`
flag still selects both SCF and DIIS. Without benchmark flags, the test suite
does not load or run benchmarks. To reduce
garbage collector memory pressure, optionally add `--heap-size-hint=2G` to Julia's
options before the script path.

## Measurements

Each operation is warmed once before taking the median of three samples.
Garbage collection runs before each sample; collection during the operation is
included in its time. Output reports elapsed milliseconds, cumulative allocated
MiB, and garbage collection milliseconds. Allocations are not peak resident memory.
Package loading and compilation of the warmed operation are excluded. Each
benchmark prints its Julia version, BLAS configuration, thread counts, CPU, and
problem dimensions. Keep those details with any results you compare.
Use the same heap hint across comparisons; an overly small hint can make garbage
collection dominate. For timing comparisons, prefer the standalone commands: the
combined test run retains compiled test code and can create more memory pressure.

The general benchmark checks Fock against a workspace-independent dense contraction,
then measures standalone and reused-workspace Fock and initialization with and
without cached noninteracting bands. Shared model construction, timing, and
reference helpers live in `benchmark_helpers.jl`.

The ODA benchmark measures three complete ODA updates. Its comparison with a
no-op projection forces interaction recomputation and also includes projection
copying overhead. The cached and recomputed density trajectories are checked for
agreement before timing. Complete solves include density initialization; the
noninteracting band cache is warm for those measurements.

The DIIS benchmark checks Pulay overlaps against the former operator-product
calculation. It measures overlaps including packing and overlaps on already packed
vectors separately, followed by three complete DIIS updates. DIIS timing
includes processing six preload densities and the current thermal-residual
convergence checks; generating the preload with five SCF updates happens outside
the timed operation. Commutator diagnostics are not timed because they are not the
current DIIS convergence residual.

The SCF benchmark measures three complete updates with linear density mixing.
As with ODA and DIIS, the noninteracting band cache is warm before timing solves.

All complete solver measurements disable early termination and omit history
recording. They measure a fixed amount of iteration work, not time to convergence
or a full-solver speedup relative to an older revision. There are no machine-specific
timing thresholds in the correctness suite. Uniform and folded solver correctness
are tested separately under `test/`; these timing scripts exercise uniform momentum.

## Smaller runs

Including a benchmark script defines its module without running measurements.
For a quick smoke run, use Julia from the repository root:

```julia
include("scripts/performance/general_benchmark.jl")
include("scripts/performance/oda_benchmark.jl")
include("scripts/performance/diis_benchmark.jl")
include("scripts/performance/scf_benchmark.jl")
GeneralBenchmark.run(layers = 2, states = 4, repeats = 1)
ODABenchmark.run(layers = 2, states = 4, repeats = 1)
DIISBenchmark.run(layers = 2, states = 4, repeats = 1)
SCFBenchmark.run(layers = 2, states = 4, repeats = 1)
```

Historical audit prototypes and raw timing logs are excluded from the maintained
benchmarks. Generate fresh results with these scripts when comparing revisions;
older DIIS measurements predate the thermal-residual convergence corrections.

## Selected orbital dependence

Run `julia --project=. scripts/performance/orbital_interaction_benchmark.jl` to
hold 16 total orbital states and 331 momenta fixed while selecting 1, 2, 4, 8,
or 16 interaction-dependent states. This reports warmed median Fock, Hartree,
and multiplication-only times, plus setup time and table memory. The script
checks exchange coefficients against direct sums and defaults to one BLAS thread.
It restores the prior BLAS thread count on exit. Use
`--orbital-interaction-benchmark` with `test/runtests.jl` to run it after tests.
The full `--benchmark` flag includes this group too. See
[`docs/src/interactions.md`](../../docs/src/interactions.md) for the API, physical
conventions and scaling model. For smaller runs, include the script and call
`OrbitalInteractionBenchmark.run(layers=5,repeats=3)`.

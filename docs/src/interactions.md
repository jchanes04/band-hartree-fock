# Orbital-dependent interactions

Use the existing constructors with `orbital_indices` to specify which entries
of `settings.iorbs` the interaction depends on. For example, if `iSL` labels
layers and spin and valley are spectators:

```julia
settings = ProblemSettings(
    iorbs = (spin=Index(2,"spin"), iSL=Index(3,"layer"), valley=Index(2,"valley")),
    momentum_grid = grid,
    params = nothing,
)
V(q) = 2π * coupling / sqrt(q^2 + screening^2)
interaction = construct_central_interaction(
    (q,a,b) -> V(q) * exp(-q * layer_spacing * abs(a.iSL-b.iSL)),
    settings;
    orbital_indices = (:iSL,),
)
```

Here `q` is a magnitude and `a`, `b` are NamedTuples of 1-based orbital values.
For several selected indices, use e.g. `orbital_indices=(:iSL,:valley)` and
access `a.iSL`, `a.valley`, `b.iSL`, `b.valley`. Their order can differ from
`settings.iorbs`. Only selected names appear in the callback.
`construct_momentum_conserving_interaction` supports the same keyword and passes
the transfer vector instead. Omitting the keyword preserves the scalar API.
Both constructors wrap transfers for lattice domains and apply the original
grid integration weights in the kernels.

The new `OrbitalInteraction` represents a density-density vertex
`V_ab(q) c†_(k+q,a) c†_(p-q,b) c_(p,b) c_(k,a)` (with the usual factor 1/2
and momentum sums). Each full orbital state is conserved along a particle line.
It supports different intra/interlayer couplings, including exchange of
interlayer-coherent densities. It does not encode arbitrary four-orbital
scattering or orbital-changing vertices. Potentials must be finite, real,
even in transfer and symmetric in `a,b`; the constructor validates the sampled
table. Supply a finite physical prescription at zero transfer.

For uniform momentum, with `rho[a,b]=<c†_b c_a>` and integration weight `w`,
the implemented contractions are

```math
\Sigma^H_{ab}=\delta_{ab} w\sum_{p,c}V_{a c}(0)\rho_{cc}(p),\qquad
\Sigma^F_{ab}(k)=w\sum_p V_{a b}(k-p)\rho_{ab}(p).
```

The mean field is `H0 + Hartree - Fock`. Hartree traces spectator indices before
applying the potential. It generally gives different diagonal fields in different
layers. Exchange retains all spectator and layer coherences. Uniform and folded
momentum, including ragged continuum folding, use the same selected-state table.
The SCF, ODA, DIIS, band accessors and reference-density subtraction paths use
these contractions automatically.

`NeutralizingBackground` removes the **entire zero-transfer Hartree channel**,
including layer-dependent uniform fields, and removes only that channel for
folded momentum. This convention is stronger than cancellation of a single
total-charge mode. To retain layer charging relative to a specified background,
use `FullHartree()` with `HFProblem(reference_density=...)`; the library then
applies the interaction to `rho-reference_density`. `NoHartree` removes all
Hartree contributions.

## Cost of additional index dependence

Let `K` be the number of physical momentum points, `B` the product of **all**
orbital dimensions and `A` the product of **selected** dimensions. For uniform
momentum:

| Quantity | Scalar | Selected indices |
|:--|:--|:--|
| Potential table (Float64 bytes) | `8 K²` | `8 K² A²` |
| Potential evaluations at construction | `K²` | `K² A²` |
| Real exchange matrix products per application | 2 | `A(A+1)` |
| Total exchange multiply/add work | about `4 K² B²` FLOPs | about `4 K² B²` FLOPs |
| Four real source/result buffers (bytes) | `32 K B²` | `32 K B²` |
| Hartree arithmetic, before output assembly | `O(K B)` | `O(K B + A²)` |

Construction also validates table symmetries in `O(K² A²)` time. The selected
workspace adds an integer permutation of `B²` entries and an `O(B)` state map;
construction of this plan is linear in `B² + A²`.

Exchange groups symmetric pairs `(a,b)` and `(b,a)` into one batch. All spectator
coherences are right-hand sides of that batch. A diagonal state pair has
`(B/A)²` right-hand sides; an off-diagonal pair has twice as many. Real and
imaginary densities use separate real BLAS products. This keeps the leading
arithmetic count independent of `A` at fixed `B`, rather than evaluating every
potential against every orbital coefficient. More dependence still costs time:
there are more BLAS calls, narrower batches, and more potential data to read.
At `A=B`, the batches have only one or two columns and lose much of the reuse of
a large matrix multiplication. There is no universal `A²` multiplier for solver
runtime.

Adding an index of dimension `d` at fixed `B` multiplies table memory and setup
evaluations by `d²`, approximately multiplies batch count by `d²`, and divides
right-hand sides per pair by `d²`. If you also enlarge the physical Hilbert space
so `B` grows by `d`, exchange work grows by `d²` and eigensolve work by `d³`.
For `K=1000`, table storage is 7.63 MiB at `A=1`, 30.52 MiB at `A=2`,
122.07 MiB at `A=4`, and 488.28 MiB at `A=8`.

For folded problems with `C` transfer channels, exchange work and buffer storage
gain a factor `C`, but the potential table is shared across channels. The packing
permutation has `B² C` entries. Folded Hartree reduces charges in `O(K C B)`
work (an upper bound for ragged channels), then applies `A×A` fields for each
output fold pair. Folding also changes the sizes and cost of the eigensolves.

Run the reproducible benchmark from the repository root:

```sh
julia --project=. scripts/performance/orbital_interaction_benchmark.jl
```

It holds `B=16` and the grid fixed, varies `A=1,2,4,8,16`, checks exchange
coefficients with direct sums, and reports warmed median Fock, Hartree and
exchange-multiplication timings, allocations, setup time, table size, Julia,
CPU and BLAS details. The default is `K=331` and one BLAS thread. Construction
times are single measurements after warming code on a small grid. To change
the grid and repeat count:

```julia
include("scripts/performance/orbital_interaction_benchmark.jl")
OrbitalInteractionBenchmark.run(layers=5,repeats=3,blas_threads=1)
```

These timings estimate interaction application cost; complete solve time also
depends on diagonalization, mixing, folding, and iterations to convergence.

### Example measurement

Measured on 2026-10-20 with Julia 1.12.3, OpenBLAS ILP64, CPU `znver3`,
one Julia thread and one BLAS thread. The grid has 331 momenta and 16 orbital
states (two layers, two spins, four valleys). Application times are medians of
five warmed samples, with garbage collection before each sample. Setup is one
measurement after warming the same constructor on a small grid.

| Selected states `A` | Fock (ms) | Multiplication only (ms) | Hartree (ms) | Setup (ms) | Table (MiB) |
|--:|--:|--:|--:|--:|--:|
| 1 (scalar) | 11.389 | 4.057 | 5.865 | 3.303 | 0.836 |
| 2 (layer) | 14.060 | 4.456 | 9.705 | 11.458 | 3.344 |
| 4 (layer, spin) | 13.547 | 5.656 | 9.539 | 45.841 | 13.374 |
| 8 (layer, valley) | 18.679 | 10.697 | 8.754 | 228.681 | 53.497 |
| 16 (all) | 48.093 | 36.485 | 10.660 | 900.970 | 213.986 |

In this run, layer-only dependence adds about 23% to a complete Fock call;
dependence on all 16 states costs about 4.22 times the scalar call. Selecting
only the layer keeps the table 64 times smaller than selecting all states.
Multiplication itself allocates no memory in any case. Full Fock calls allocate
about 14.4–14.6 MiB for conversion and owned output tensors. The largest setup
allocates 214.841 MiB, including its table and momentum arguments. Small timing
differences, such as `A=4` versus `A=2`, should be treated as measurement and
batch-efficiency variation; these values are workload-specific estimates.

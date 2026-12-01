# Interaction-driven QWZ transition

Generated with Julia 1.12.3. Fixed bare mass `-1.0`, T=`0.02`, grid `(31, 31)`.

![Interaction-driven QWZ transition](topology.png)

| U | Orbital polarization | Effective mass | HF gap | HF Chern | Bare Chern | E/cell | F/cell | Residual |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 0 | 0.491169158 | -1 | 2 | -1 | -1 | -1.62412297 | -1.62412297 | 0 |
| 1 | 0.59821428 | -1.29910714 | 1.40178572 | -1 | -1 | -1.44786056 | -1.44786056 | 9.08114803e-10 |
| 2 | 0.737772297 | -1.7377723 | 0.524455405 | -1 | -1 | -1.30885434 | -1.30885435 | 4.97809671e-10 |
| 2.30853111 | 0.787762649 | -1.90928729 | 0.181425417 | -1 | -1 | -1.27658507 | -1.27658756 | 9.59374289e-10 |
| 2.45853111 | 0.813493874 | -2 | 1.88218663e-09 | NaN | -1 | -1.26308583 | -1.26311476 | 6.26208754e-10 |
| 2.60853111 | 0.836446561 | -2.09094844 | 0.181896879 | 2.35841078e-16 | -1 | -1.25117531 | -1.25117775 | 9.05649469e-10 |
| 3 | 0.876281129 | -2.31442169 | 0.628843388 | 1.92527201e-16 | -1 | -1.22537713 | -1.22537713 | 8.68392185e-10 |
| 4 | 0.926789665 | -2.85357933 | 1.70715866 | 1.80763607e-16 | -1 | -1.18030542 | -1.18030542 | 7.89526016e-10 |

- PASS: All HF solves converged
- PASS: Half filling is preserved
- PASS: Average interorbital coherence vanishes
- PASS: HF bands match the independent local self-energy
- PASS: Polarization and mass agree with scalar self-consistency
- PASS: Energy and free energy match the scalar reference
- PASS: Gapped HF Chern numbers match the effective-mass phases
- PASS: Bare topology stays fixed while the HF topology changes
- PASS: HF Berry fluxes sum to the Chern number
- PASS: The transition closes the HF gap and has no assigned invariant

The finite-grid scalar reference predicts a closing at U=2.4585311115487976. The bare mass and hopping are unchanged throughout the sweep.

Only gapped HF bands receive a Chern number. NaN denotes the gap-closing solution, where the occupied-band invariant is undefined.

The scalar reference solves m_eff=m-U*p_z/2 independently of the library's tensor HF solver. It also checks the interaction double-counting correction and entropy.

These results describe the uniform HF ansatz, not an exact many-body phase boundary or a search over all competing orders.

See the [example description](../../README.md) for conventions and reference equations.

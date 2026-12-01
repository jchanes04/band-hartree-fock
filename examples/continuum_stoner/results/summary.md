# Continuum Stoner spin polarization

Generated with Julia 1.12.3. `hbar=M=k_B=1`, target density `0.15915494309189535`, T=`0.05`, grid `(41, 41)`, spacing `0.12`.

![Continuum Stoner spin polarization](stoner.png)

| g | n_up | n_down | Polarization | E/particle | F/particle | Residual |
| --: | --: | --: | --: | --: | --: | --: |
| 0 | 0.0795774715 | 0.0795774715 | 0 | 0.25821869 | 0.241774885 | 0 |
| 4 | 0.0795774721 | 0.079577471 | 6.96596312e-09 | 0.417373633 | 0.400929828 | 8.33522549e-10 |
| 8 | 0.159120873 | 3.40703353e-05 | 0.99957186 | 0.504157484 | 0.495873836 | 1.56272243e-10 |

- PASS: All HF solves converged
- PASS: Physical density is preserved
- PASS: Continuum momentum weights are correct
- PASS: Continuum grids have open boundaries
- PASS: Contact HF spectra have the expected opposite-spin shifts
- PASS: Interaction energies equal g*n_up*n_down
- PASS: Free energies include the spin-resolved entropy
- PASS: Densities satisfy the stationary Fermi equations
- PASS: Spin-diagonal solutions stay spin diagonal
- PASS: Weak coupling restores spin balance
- PASS: Strong coupling produces polarization
- PASS: Polarization lowers the strong-coupling free energy
- PASS: Infinite-cutoff continuum DOS agrees within two percent
- PASS: The momentum cutoff has negligible occupation

At g=8, F_polarized/n - F_balanced/n = -0.06421093533717326. The comparison is at the same total density and temperature.

The T=0 infinite-cutoff HF criterion is g_c=2pi. The finite-temperature points illustrate two regimes; they do not locate a finite-temperature critical coupling.

Maximum relative error against the infinite-cutoff finite-temperature DOS: 0.00034181621120202895. The exact contact energy and spectrum identities are tested on the actual finite grid.

This is a uniform, bare-contact-coupling HF toy model. The spin field is used only in the initial density and is absent from the solved Hamiltonian.

See the [example description](../README.md) for conventions and reference equations.

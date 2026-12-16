# Optics and lasers (paraxial beams)

**Why.** The paraxial wave equation is the Schrödinger equation with the propagation distance $z$ as time, so the solver can be checked against classical optics results.
The mapping (units, index profile, Kerr medium) and the way to set up your own run are on [Units-free mode](../units_free_mode.md).

**Tests** (`tests/ULDM/optics/`, helpers in `optics_common.py`; "run_all" = part of `python tests/run_all.py`). Errors are the measured values quoted in the test docstrings (RTX 3070).

| Test | Reference solution | Measured | run_all |
|---|---|---|---|
| `test_optics_gaussian_beam.py` | free Gaussian beam: width, Gouy phase, curvature (1D, 2D) | rounding, $\sim10^{-15}$ | yes |
| `test_optics_thin_lens.py` | beam through a thin lens: focal shift, waist (ABCD) | rounding, $\sim10^{-14}$ | yes |
| `test_optics_fresnel_slit.py` | Fresnel integrals, slit at $N_F=8,4,2,0.5$ | $\le1.5\times10^{-5}$ relative L2 of $\lvert A\rvert^2$ | yes |
| `test_optics_talbot.py` | exact Fourier sum, Talbot images at $z_T$, $z_T/2$, $z_T/4$ | $\sim10^{-14}$ | yes |
| `test_optics_coupler.py` | supermodes of a double slab waveguide, coupling length | $5\times10^{-3}$ vs exact supermodes | yes |
| `test_optics_kerr_soliton.py` | bright spatial soliton $\mathrm{sech}$ in a Kerr slab (order 4) | $2.5\times10^{-7}$ relative L2 | yes |
| `test_optics_grin_fibre.py` | parabolic-index fibre: Hermite-Gauss mode, Ehrenfest oscillation, self-imaging | $\sim10^{-7}$ to $10^{-6}$ | no |
| `test_optics_waveguide.py` | guided modes of a step-index slab (exact transcendental equations) | propagation constants to $10^{-5}$ | no |
| `test_optics_absorbing_boundary.py` | sponge (`use_sponge=True`) absorbing a tilted beam; WKB transmission, step reflection | 99.1 % absorbed, 0.84 % reflected | no |
| `test_optics_kerr_spm.py` | self-phase modulation of a plane wave, exact phase $g A_0^2 z$ | rounding, $\sim10^{-14}$ | no |
| `test_optics_kerr_collision.py` | soliton collisions: conserved $N$, $P$, $E$; in-phase attraction, out-of-phase repulsion; $N=2$ soliton recurrence | $dN\sim10^{-13}$, $dE\sim3\times10^{-7}$ | no |
| `test_optics_kerr_townes.py` | 2D Townes soliton, critical power $P_c=N_c/(2\lvert g\rvert)$ with $N_c=11.70$ | $\lvert N_c-11.70\rvert<0.005$; stationary profile $4\times10^{-4}$ | no |

Run one test: `python tests/ULDM/optics/test_optics_talbot.py`. Each test writes a figure (analytic solid, numerical dashed) to `tests/ULDM/results/optics/` (git-ignored).

**What it shows.** Free propagation is exact in the spectral scheme, so the free-space tests agree to rounding. Errors above rounding come from the splitting (potential and nonlinear terms).

**Limits (measured, stated in the tests).**

- A discontinuous index (step-index waveguide) reduces the order of the split-step scheme to about first order in $h$ and does not improve with a finer grid at fixed $h$.
- A sharp aperture is limited by the sampled discontinuity, not by the propagation; the slit test therefore uses Gaussian-smoothed edges.
- The 2D Townes test checks only the qualitative threshold (below critical power the beam spreads, above it the peak grows); the collapse itself is stopped by the grid.
- The Kerr tests use order 4 because order-2 interior snapshots would need the nonlinear half kick undone.
- The box is periodic: choose it so large that the field vanishes at the edge (the Talbot test uses the periodicity on purpose).

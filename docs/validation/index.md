# Validation and tests

Run the registered checks with a regular Python interpreter (without `-O`). The solver tests use CuPy and an NVIDIA GPU. Standalone studies may only generate data. See the catalogue for the scope of each check.

```
python tests/run_all.py                      # both registered suites, including long GPU tests
python tests/run_all.py --suite regression
python tests/run_all.py --suite validation
python tests/run_all.py --list               # list checks without loading CuPy
python tests/ULDM/test_lho_analytic.py       # any single test, from the repository root
```

Run scripts marked `standalone` in the [catalogue](../tests_catalog.md) separately.

## What the checks establish

- **Time and space.** `test_sp_refinement.py` compares the complex field and density of a smooth 1D Schrödinger–Poisson mode. At fixed $N=12$, four runs with 5, 10, 20 and 40 steps give two adjacent order estimates. The test rejects unresolved differences using repeat and time-reversal errors. The spatial scan compares coincident samples at $N=6,12,24$ and bounds the effect of halving the time step. These checks cover wave evolution alone. The breathing-soliton orbit tests estimate particle order separately.
- **Gravity.** `test_gravity_couplings.py` checks a Fourier mode on a rectangular box and compares one-step responses on a small periodic cube with an independent Fourier sum. Perturbations include two wave sources, gas, particles, a sink and their superposition. This measures instantaneous coupling strengths, not long-term orbit accuracy.
- **Periodic sinks.** `test_periodic_sink_vector.py` compares the signed pair acceleration with the radial model and a periodic Gaussian Fourier sum for a point receiver. At $\sigma/L=0.025$ the axial vector error is about 0.038% at $L/8$ and 1.35% at $L/4$. The latter fails a 1% accuracy target. Other directions, widths and orbital errors require separate checks.
- **Particle orbits.** In a breathing soliton the time-centred test compares five trajectories at the same physical times. Over the first 0.01 Gyr it checks each adjacent order inside a single interpolation cell in the orbital plane. Over 0.2 Gyr it checks both overlapping factor-four estimates and reports every adjacent order. See [particle convergence](particle-orbit-convergence).
- **Particle restart.** `test_restart_particles.py` compares the states at steps 9 and 10 with their loaded checkpoints, then checks each subsequent step through step 20. This includes the formation tracker and absorption history. Serialized arrays must match in dtype, shape and bytes. Continuations allow roundoff from particle deposition. The sink pair kernel check requires `mpmath` from the test extra.
- **Absorption.** `test_absorption_integral.py` compares the sink gain and field loss with the incident flux in SI units over ten scheduled steps. It repeats the measurement at half exposure. This is a weak-absorption test in a plane wave.
- **Energy.** `test_independent_energy.py` reconstructs one absorption event from states before and after the event. The `between_events` residual closes the bookkeeping by construction. It cannot establish physical dissipation. A separate oscillator run checks the energy envelope and drift over four periods.

## Reference solutions

| Part | Reference | Page |
|---|---|---|
| Schrödinger solver | exact harmonic oscillator, 1D to 3D | [Harmonic oscillator](lho.md) |
| Schrödinger solver as a paraxial-beam solver | textbook beam, lens, grating, waveguide and Kerr results | [Optics and lasers](optics.md) |
| Self-interaction | Bogoliubov dispersion, sech soliton, plane-wave phase, ODE | [Self-interaction](selfint_tests.md) |
| Gas hydrodynamics | exact Riemann solution, Sedov similarity solution, Rayleigh equation | [Gas hydrodynamics](gas_hydro.md) |
| Other codes | same initial condition in jaxion and PyUltraLight | [Cross-code comparison](cross_code.md) |
| Everything else (particles, sinks, solitons, Poisson, restart, ...) | see the catalogue | [Test catalogue](../tests_catalog.md) |

The bitwise regression references (a maintainer tool, not part of this distribution) check that a code change does not alter results at all; they are
not physics validation. See [Performance notes](../performance_notes.md) for run times.

Each class page also has its own *Performance and validation* page with the checks of that class.

```{toctree}
:maxdepth: 1
:hidden:

lho
optics
selfint_tests
gas_hydro
cross_code
../tests_catalog
```

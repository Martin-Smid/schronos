(prop-validation)=
# Performance and validation

(prop-cost)=
## Cost and precision

FFT calls per method on the periodic path. The default configuration enables gravity and disables self-interaction and the sponge.

| Method (condition) | `rfftn` | `irfftn` | `fftn` | `ifftn` |
|---|---|---|---|---|
| `compute_kinetic_propagator`, `compute_static_potential_propagator`, `compute_self_interaction_potential`, `compute_sponge_potential` | 0 | 0 | 0 | 0 |
| `solve_poisson`, `compute_gravity_potential` (`use_gravity=True`) | 1 | 1 | 0 | 0 |
| `compute_gravity_potential` with `use_gravity=False` | 0 | 0 | 0 | 0 |
| `compute_total_potential`, `compute_total_propagator` without `gravity_potential` (`use_gravity=True`) | 1 | 1 | 0 | 0 |
| the same with `gravity_potential` given | 0 | 0 | 0 | 0 |
| `compute_force_grids_from_potential`, `dim` = 3 (`dim` = 2 gives 1 and 2, `dim` = 1 gives 1 and 1) | 1 | 3 | 0 | 0 |
| `Wave_function.drift` (application of a kinetic propagator, per wave function; complex $\psi$) | 0 | 0 | 1 | 1 |

With `self_int_model` enabled or a sponge the methods above add no FFT (the potentials are evaluated pointwise); the extra FFTs of the sponge belong to the energy bookkeeping
in `Evolution_Class` ([Time evolution, Cost](ev-cost)).

The real transforms transform and store only the half spectrum (last axis `N // 2 + 1`); the number of calls equals that of the complex transforms.
The kinetic drift of $\psi$ stays on the complex `fftn` / `ifftn` because $\psi$ is complex. Totals per step for whole configurations are in
[Time evolution, Cost](ev-cost).

Persistent periodic half-spectrum arrays (3D): `_poisson_denominator` (`float64`, 1.03 MiB at N = 64, 64.5 MiB at N = 256), `_poisson_zero` (`bool`, 0.13 and 8.1 MiB) and
`_force_k` (three `complex128` arrays, 6.2 MiB and 387 MiB). Kinetic propagators and grid-shaped static propagators use 16 bytes per cell. A scalar static potential produces a scalar factor.

**Precision.** The Poisson input and force grids use `float64`. Spectra and propagators use `complex128`. The diagonal self-interaction potential is real. Adding the sponge makes the total potential complex.

(prop-real-fft)=
## Real FFT validation

The periodic solver stores the nonredundant half of the spectrum on the final axis. The public tests compare Poisson and force results with full complex transforms on odd and even grids.

The isolated solve uses one forward and one inverse real FFT on a larger padded grid. It caches the real kernel spectrum after first use. Isolated force grids use finite differences without FFTs.

(prop-examples)=
## Examples

Both need a CUDA GPU, run from the repository root, write nothing to disk (the constructors create no output folder) and take a few seconds. On Windows call
`examples._runtime.configure_cuda_on_windows()` before CuPy is imported, as the scripts in `examples/` do.

### (a) Poisson solver on a known solution

For $\rho = \rho_0 + A\cos x\cos 2y$ on $[-\pi,\pi)^3$ one has $k^2 = 5$, so $\Phi = -4\pi G A\cos x\cos 2y/5$ (zero mean).

```python
import sys
sys.path.insert(0, ".")
from examples._runtime import configure_cuda_on_windows
configure_cuda_on_windows()
import numpy as np
import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Propagator_Class import Propagator_Class

sim = Simulation_Class(dim=3, boundaries=[(-np.pi, np.pi)] * 3, N=32, total_time=0.01, h=1e-3)
prop = Propagator_Class(sim)
x, y, _ = sim.grids
rho = 3.0 + 2.0 * cp.cos(x) * cp.cos(2 * y)
phi_exact = -4 * np.pi * prop.G * 2.0 * cp.cos(x) * cp.cos(2 * y) / 5.0
phi = prop.compute_gravity_potential(rho)
print("amplitude", float(cp.abs(phi_exact).max()))
print("max error", float(cp.abs(phi - phi_exact).max()))
print("relative error", float(cp.abs(phi - phi_exact).max() / cp.abs(phi_exact).max()))
print("mean of phi", float(phi.mean()), phi.dtype)
```

The potential has amplitude about `2.26e-5` and zero mean to rounding precision.

### (b) Kinetic propagator on a plane wave

A plane wave $\psi=e^{ik_0x}$ with $k_0 = 2\pi m/L$ is an eigenfunction of $\hat K$: after one application the phase must be $-\tilde\hbar k_0^2 h/2$ everywhere and
the modulus 1.

```python
import sys
sys.path.insert(0, ".")
from examples._runtime import configure_cuda_on_windows
configure_cuda_on_windows()
import numpy as np
import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Propagator_Class import Propagator_Class

L = 20.0
sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=32, total_time=0.01, h=1e-3)
prop = Propagator_Class(sim)
k0 = 2 * np.pi * 3 / L
psi0 = cp.exp(1j * k0 * sim.grids[0])
K = prop.compute_kinetic_propagator()                    # time_factor = 1: one full step of length h
psi1 = cp.fft.ifftn(cp.fft.fftn(psi0) * K)               # what Wave_function.drift does
ratio = psi1 / psi0
phase_expected = -sim.h_bar_tilde * k0 ** 2 * sim.h / 2
print("expected phase", phase_expected)
print("numeric phase ", float(cp.angle(ratio[0, 0, 0])))
print("phase spread over the grid", float(cp.abs(ratio - ratio[0, 0, 0]).max()))
print("modulus - 1", float(cp.abs(cp.abs(ratio) - 1).max()))
```

The expected phase is about `-0.0034832` radians and the modulus stays at one to rounding precision.

(prop-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_propagator_operators.py` | operators against analytic results: Poisson solution to 1e-12 with zero mean, kinetic phase and half step, force grids for `dim` 1, 2, 3, half step of `compute_total_propagator` |
| `tests/other/test_propagator_rfft.py` | real-FFT Poisson solver and forces against the explicit full-FFT formulas (`dim` 1–3, N = 16, 17, 32, smooth fields and noise, 1e-12) and the analytic harmonic density |
| `tests/ULDM/test_poisson_isolated.py`, `tests/ULDM/test_isolated_gravity_dynamics.py` | periodic defaults, isolated potential convergence and forces, stationary soliton, and pair acceleration |
| `tests/other/test_propagator_sources.py` | all methods use the propagator's own copy of `h_bar_tilde` (also after `sim.h_bar_tilde` is changed); `_poisson_denominator` is `float64` and gives bit for bit the same Poisson solution as a complex denominator |
| `tests/other/test_propagator_external_density.py` | the `use_external` switch and `overwrite_density` |
| `tests/other/test_propagator_external_density_callers.py` | which callers use the external density (table in [Poisson solver](prop-external-density)) |
| `tests/other/test_propagator_sink_low_dim.py` | the analytic sink potential for `dim` 1, 2, 3 (a stand-in sink, no evolution) |
| `tests/other/test_kick_total_propagator_count.py` | one total propagator per kick without self-interaction (bitwise equal $\psi$), one per wave function with it |
| `tests/other/test_static_propagators_edge.py` | static propagator keys: edge factor 0.5 only in order 2 |
| `tests/other/test_self_int_default.py` | only that the self-interaction is off by default |
| `tests/ULDM/test_selfint_models.py`, `test_selfint_kerr.py`, `test_selfint_ispin.py`, `test_selfint_conservation.py` | self-interaction models: switch, units, exact phase, Bogoliubov, solitons, vector kick against an ODE solver, symmetries, energy, convergence orders |

Tests that call its methods directly (search by name): `tests/particle/test_particle_breathing_soliton.py`, `tests/particle/test_particle_kepler_orbit.py`,
`tests/sink/test_sink_force_vs_analytic.py` and `tests/sink/test_sink_force_smoothing.py` (`compute_force_grids_from_potential`, the last also `compute_gravity_potential`),
`tests/gas/test_gas_gravity_work_conservation.py` and `tests/gas/test_gas_internal_energy_positive.py` (`solve_poisson` and the force grids),
`tests/sink/test_sink_gravity_single_count.py` (a recording stand-in replaces the propagator; one gravity solve per kick). Everything else reaches the class
through `initialize_simulation` / `evolve`.

(prop-unverified)=
## Validation scope

The analytic operator checks cover individual split-step factors. They do not measure convergence of the complete composition at production resolution. The force comparisons cover smooth fields and random noise, with the periodic even-grid Nyquist derivative suppressed by construction.

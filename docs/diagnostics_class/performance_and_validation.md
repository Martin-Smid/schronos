# Performance and validation

(diag-cost)=
## Cost, per call

The wave kinetic calculation uses two forward complex FFTs per wave function ($m\psi$ and the regularized density amplitude) and reductions over the Fourier grid. The periodic gravity solve adds a forward and an inverse real FFT when gravity is enabled. Sink deposition, the analytic sink potential and self-interaction can add work. Evolution converts the returned scalar results to Python floats for logging, which can synchronize the GPU.

(diag-dim)=
## Dependence on `dim`

| Part | Dimensions |
|---|---|
| Wave kinetic energy and periodic grid gravity | 1D, 2D and 3D |
| Radial profile | Absolute distance in 1D, circular average in 2D and spherical average in 3D |
| Optional diagnostics | Centre of mass and wave momentum in all dimensions, wave angular momentum in 2D and 3D |
| Rotation-curve output | 3D only |

(diag-example)=
## Diagnostics against analytic solutions

Use the initialized simulation’s `Diagnostics` object with stand-in wave functions that supply `.psi` and `calculate_density()`.
Box $L = 19.2$, $N = 32$, 3D, default units. Exact values: plane wave $\psi = A e^{ikx}$, $k = 2\pi n/L$: $K_\mathrm{flow} = \tfrac12\tilde\hbar^2k^2A^2L^3$, $U_\mathrm{quantum} = 0$;
real Gaussian $\psi = A e^{-r^2/4\sigma^2}$ with mass $M = A^2(2\pi\sigma^2)^{3/2}$: $U_\mathrm{quantum} = 3\tilde\hbar^2M/(8\sigma^2)$, $K_\mathrm{flow} = 0$; the same Gaussian times $e^{ikx}$:
$K_\mathrm{flow} = \tfrac12\tilde\hbar^2k^2M$; density $\rho = \rho_0\,(1+\varepsilon\cos kx)$: $W_\mathrm{self} = -\pi G\rho_0^2\varepsilon^2L^3/k^2$.

```python
import numpy as np
import cupy as cp

from schronos.Classes.Simulation_Class import Simulation_Class

N, L = 32, 19.2
sim = Simulation_Class(
    dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N,
    total_time=0.01, h=1e-3, use_gravity=True, use_units=True,
    m_s=2.5e-22,
)
sim.initialize_simulation()

diag = sim.evolution.diagnostics
hb, G = sim.h_bar_tilde, sim.G
x, y, z = sim.grids
k = 2 * np.pi * 3 / L

class WF:                                             # stand-in with the two members Diagnostics uses
    def __init__(self, psi): self.psi = cp.asarray(psi, dtype=cp.complex128)
    def calculate_density(self): return cp.abs(self.psi) ** 2

K, U, _ = diag._compute_kinetic_energy([WF(0.7 * cp.exp(1j * k * x))])
print(float(K), 0.5 * hb**2 * k**2 * 0.7**2 * L**3, float(U))

s, A = 1.0, 2.0
r2 = x**2 + y**2 + z**2
M = A**2 * (2 * np.pi * s**2) ** 1.5
K, U, _ = diag._compute_kinetic_energy([WF(A * cp.exp(-r2 / (4 * s**2)))])
print(float(U), 3 * hb**2 * M / (8 * s**2), float(K))

# boosted Gaussian: K_flow = hb^2 k^2 M / 2, U_quantum unchanged
K, U, _ = diag._compute_kinetic_energy([WF(A * cp.exp(-r2 / (4 * s**2)) * cp.exp(1j * k * x))])
print(float(K), 0.5 * hb**2 * k**2 * M, float(U), 3 * hb**2 * M / (8 * s**2))

rho0, eps = 3.0, 0.2
rho = rho0 * (1 + eps * cp.cos(k * (x + L / 2)))
W_self, W_static, W = diag._compute_potential_energy([], rho, 0.0)
print(float(W_self), -np.pi * G * rho0**2 * eps**2 * L**3 / k**2)
```

The second printed value in each comparison is the analytic reference. The plane wave and cosine density are individual Fourier modes. The Gaussian formulas describe an unbounded domain, so a periodic grid approximates them when the field is well resolved and small near the boundaries.

(diag-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_checkpoint_extras.py`, `test_checkpoint_switches.py` | `E_diss_uldm_total` and the class switches survive a checkpoint |
| `tests/other/test_sponge_energy.py` | `E_diss` (sponge) keeps `E_tot_cons` conserved; the booked sum continues after a resume |
| `tests/other/test_diagnostics_gas_internal_energy_once.py` | the gas internal energy is counted once in `U_iso`, whatever other systems exist |
| `tests/other/test_diagnostics_kinetic_parseval.py` | Fourier reduction agrees with direct spectral gradients on even and odd grids, including Nyquist modes and non-unit multiplicity |
| `tests/other/test_diagnostics_kinetic_multiplicity.py` | Analytic plane-wave and amplitude-modulated fields verify the kinetic terms and their multiplicity-squared scaling |
| `tests/other/test_diagnostics_dim_agnostic.py` | Energy, optional diagnostic columns, periodic centre of mass, peak locations and radial profiles across dimensions, with gas cases in 1D and 2D |
| `tests/other/test_scribe_diagnostics_fixes.py` | `W_self`, `W_static`, `W` bit for bit equal to the old formula (without sinks, with a static potential, with sinks with and without `smooth_force`); `sink_potential` is not called without sinks; `static_potential` is not re-evaluated at a record, and a replaced function is used |
| `tests/other/test_radial_profile_center.py` | `compute_radial_profile` (N = 16): the centre cell is the first bin (centre `RADIAL_PROFILE_R_MIN / 2`, value of that cell); sums and counts of all bins agree with an independent NumPy loop; every cell with $r \le 0.95 \cdot L/2$ is counted once; all other bins equal the old formula |

(diag-unverified)=
## Output limits

- The analytic sink self-energy sums pairs within each sink system. Cross-system sink pairs are outside that sum.
- The energy ledger has event-specific coverage. See [the dissipation terms](diag-dissipation) before interpreting drift or jumps in `E_tot_cons`.
- Rotation curves require 3D. A failed component is skipped for that output time and increments the failure counter.

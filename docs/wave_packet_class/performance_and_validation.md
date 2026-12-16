# Performance and validation

The example uses NumPy, CuPy and an installed `schronos` package. The tables give reference measurements and repository test coverage.

(wp-cost)=
## Cost

`create_psi_0` for the Gaussian runs on the GPU and copies the result to the host; the profile file path is interpolated with `scipy` on the host (three grid copies with `cp.asnumpy`). The momentum factor is built on the host for every packet type, once per `Packet`, as a `complex128` grid ($16N^3$ bytes: 0.5 MiB at N = 32, 4 MiB at N = 64) that stays allocated for the lifetime of the `Packet` (`wf.packet_creator`). For non-zero momenta its construction also needs temporary host arrays (a grid copy, the real phase, the product): the peak was 1.25 MiB at N = 32 and 10 MiB at N = 64, 2.5 times the factor (`tracemalloc`, host NumPy arrays only **[run]**); for all-zero momenta there is no temporary and the grids are not copied. Times were not measured separately; the constructor of a whole `Wave_function` is on [Wave function](wf-cost).

(wp-example)=
## Example: Gaussian, momentum factor, LHO, profile table

Box $L=19.2$ kpc, N = 32, 3D, default units. Closed forms: the Gaussian of [Packet types](wp-types) has $\int\lvert\psi_0\rvert^2dV=\prod_d(2\sqrt\pi\sigma_d)^{-1}$; the momentum factor has the phase step $p\,\Delta x/\tilde\hbar$ per cell; the LHO ground state has the shape of the Gaussian and unit mass.

```python
from importlib.resources import as_file, files

import cupy as cp
import numpy as np
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_Packet_Class import Packet

profile = files("schronos").joinpath("solitons", "GroundState(1).dat")

sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=32,
                       total_time=0.01, h=1e-3, m_s=2.5e-22)
hb, dV = sim.h_bar_tilde, sim.dV

def packet(packet_type="gaussian", **kw):
    args = dict(packet_type=packet_type, dim=3, grids=sim.grids, dx=sim.dx, h_bar_tilde=hb,
                means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    args.update(kw)
    return Packet(**args)

# 1) Gaussian: type, mass, centre
sig = [1.0, 1.5, 0.8]
psi = packet(means=[1.2, -0.6, 0.0], st_deviations=sig).create_psi_0()
M_exact = np.prod([1 / (2 * np.sqrt(np.pi) * s) for s in sig])
centre = [float(cp.asnumpy(g)[np.unravel_index(np.abs(psi).argmax(), psi.shape)]) for g in sim.grids]
print("gaussian:", type(psi).__name__, psi.dtype, "mass", float(np.sum(np.abs(psi) ** 2) * dV), M_exact,
      "rel. error", abs(float(np.sum(np.abs(psi) ** 2) * dV) / M_exact - 1), "maximum at", centre)

# Momentum factor and phase step per cell
p = 0.3
psi = packet(momenta=[p, 0, 0]).create_psi_0()
step = np.angle(psi[1:, 16, 16] / psi[:-1, 16, 16]).mean()
print("phase step per cell", step, "expected", p / hb * sim.dx[0])
x = cp.asnumpy(sim.grids[0]).astype(np.float64, copy=False)
for mom in (0.2, 5.0, 50.0):
    f = packet(momenta=[mom, 0, 0]).momentum_propagator
    ref = np.exp(1j * (mom / hb) * x)
    print(f"p={mom}: dtype {f.dtype}, max phase {np.abs(mom / hb * x).max():.1f}, max|f - f64| {np.abs(f - ref).max():.1e}, max||f| - 1| {np.abs(np.abs(f) - 1).max():.1e}")
print("zero momenta: f == 1 everywhere:", bool(np.all(packet().momentum_propagator == 1)))

# 1b) width: st_deviations is the amplitude sigma, the density has sigma / sqrt(2); a packet that does not fit the box
x0 = cp.asnumpy(sim.grids[0])[:, 0, 0]
rho = (np.abs(packet(st_deviations=[1.0, 1.5, 0.8]).create_psi_0()) ** 2).sum(axis=(1, 2))
print("density std along x:", float(np.sqrt((rho * x0 ** 2).sum() / rho.sum())), "sigma / sqrt(2) =", 1 / np.sqrt(2))
wide = packet(st_deviations=[8.0] * 3).create_psi_0()
print("sigma = 8: mass on the box", float(np.sum(np.abs(wide) ** 2) * dV), "infinite space", (2 * np.sqrt(np.pi) * 8.0) ** -3)

# 1c) blank
blank = packet("blank").create_psi_0()
print("blank:", type(blank).__name__, blank.dtype, blank.shape, "all zero:", bool(np.all(blank == 0)))

# 3) LHO: NumPy array, unit mass, same shape as the Gaussian
lho = packet("LHO").create_psi_0()
gauss = packet().create_psi_0()
ratio = np.abs(lho) / np.abs(gauss)
print("LHO: array module", type(lho).__module__, lho.dtype, "mass", float(np.sum(np.abs(lho) ** 2) * dV), "shape ratio spread", float(np.abs(ratio / ratio[16, 16, 16] - 1).max()))

# 4) profile file: table and the relation of the two soliton masses
with as_file(profile) as path:
    pf = packet(path)
    table = pf.read_ground_state_data(path)
    mass = hb**2 / sim.G * pf.compute_original_soliton_mass(path)
print("table:", table.dtype, table.shape, table[0], table[-1], "equal r:", int((np.diff(table[:, 0]) == 0).sum()))
print("compute_original_soliton_mass * hb^2/G =", mass)
```

Result (**[run]**):

| Check | Computed | Reference | Difference |
|---|---|---|---|
| Gaussian, $\sigma=(1,1.5,0.8)$, mass | 0.018706993 | 0.018706992 | $4.8\times10^{-8}$ relative |
| Gaussian, centre $\mu=(1.2,-0.6,0)$ | maximum at (1.2, −0.6, 0.0) | $\mu$ | the maximum is on a grid point |
| Gaussian, $\sigma_x=1$, standard deviation of the density along $x$ | 0.70710678114 | $\sigma/\sqrt2=0.70710678119$ | $5\times10^{-11}$ |
| Gaussian, $\sigma=8$ in the box $L=19.2$, mass | $3.30\times10^{-5}$ | infinite space $4.38\times10^{-5}$ | the packet does not fit the box |
| `"blank"` | NumPy `complex128`, shape (32, 32, 32), all zero | zeros | exact |
| momentum $p=0.3$, phase step per cell | 0.02295104497 | $p\Delta x/\tilde\hbar=0.02295104497$ | $<10^{-16}$ absolute |
| momentum factor, $p=0.2,\ 5,\ 50$ | dtype `complex128`; $\max\big\lvert\lvert f\rvert-1\big\rvert$ $2.2\times10^{-16}$, $2.2\times10^{-16}$, $1.1\times10^{-16}$ | 1 | rounding level, independent of the phase |
| zero momenta | $f=1$ everywhere | 1 | exact |
| LHO | NumPy `complex128` array, mass 1.0 | the Gaussian shape | modulus ratio constant to $7\times10^{-16}$ |
| profile table | `float64`, shape (2049, 2), first row (0, 1), last row (11.8, 0), no pair of equal $r$ | file | |
| $\tilde\hbar^2/G\cdot$`compute_original_soliton_mass` | $5.3090068344\times10^{7}$ | $M_\mathrm{file}$ of `Wave_function`, $5.3090068344\times10^{7}$ | $\lesssim10^{-15}$ relative |

The example tests the formulas and the types of the four constructions (Gaussian, blank, LHO, profile table) and the double-precision momentum factor; the field built from a file is compared with an analytic profile by `test_packet_profile_and_inputs` (below), the rescaling in [Wave function](wf-rescale); non-periodic momenta are not tested. The Gaussian was also built for `dim` 1 and 2 (N = 64, $L=9.6$): masses 0.2820948 and 0.07957747 against the closed forms 0.2820948 and 0.07957747 **[run]**.

(wp-lho)=
## LHO against the exact solutions of the solver

The LHO packet is the initial state of an analytic test of the Schrödinger solver: 1D, `use_units=False` ($\tilde\hbar=1$, $m=1$), `use_gravity=False`, potential $V=\omega^2x^2/2$ as `static_potential`, $\omega=1$, box $L=24$, N = 128, one period $T=2\pi$, 8 snapshots. `Wave_vector_class(packet_type="LHO", ...)` makes the state (**[test: `tests/other/test_lho_analytic.py`]**, about 70 s). The exact solution is evaluated at the recorded snapshot times (`sim.accessible_times`), not at nominal times. Error definitions (the maximum is over the 8 snapshots; the column "Order, $h$" of the table gives the order of the evolution and the step):

- density: $\max\lvert\rho-\rho_\mathrm{exact}\rvert/\max\rho_\mathrm{exact}$ ($\rho_\mathrm{exact}=\rho_0$ for the ground state);
- phase (ground state): $\max\big\lvert\arg\big(\psi(t)/\psi(0)\cdot e^{i\omega t/2}\big)\big\rvert$ at the cell of the maximum of $\rho_0$, so the global phase $e^{-i\omega t/2}$ is removed; the "ground state" error in the table is the larger of the density and the phase error;
- displacement: $\max\lvert\langle x\rangle-x_0\cos\omega t\rvert$;
- squeezed: $\max\lvert\langle x^2\rangle-\langle x^2\rangle_\mathrm{exact}\rvert/(\langle p^2\rangle_0/\omega^2)$.

| State | Exact solution | Order, $h$ | Largest error |
|---|---|---|---|
| ground state ($\sigma=1/\sqrt\omega$, and $\sigma=0$, which takes $\omega$; the two states are bitwise equal) | $\lvert\psi\rvert^2$ constant, $\psi(t)=\psi(0)e^{-i\omega t/2}$ | 2, 0.004 / 0.002 | $2.1\times10^{-6}$ / $5.2\times10^{-7}$ (density and phase) |
| displaced ($x_0=3$): coherent state | $\langle x\rangle=x_0\cos\omega t$; $\lvert\psi\rvert^2$ the Gaussian shifted by $x_0\cos\omega t$ | 2, 0.004 / 0.002 | $9.4\times10^{-6}$ / $2.4\times10^{-6}$ ($\langle x\rangle$); $8.2\times10^{-6}$ / $2.1\times10^{-6}$ (density, relative to its maximum) |
| squeezed ($\sigma=0.6$) | $\langle x^2\rangle=\tfrac{\sigma^2}{2}\cos^2\omega t+\tfrac{1}{2\sigma^2\omega^2}\sin^2\omega t$ | 2, 0.004 / 0.002 | $4.2\times10^{-6}$ / $1.1\times10^{-6}$ (relative to $\langle p^2\rangle_0/\omega^2$) |
| displaced | as above | 4, 0.004 | $2\times10^{-12}$ (larger of the $\langle x\rangle$ and density errors) |

The error of the second-order evolution falls by a factor 4 when $h$ is halved (ratio between 3.5 and 4.5 in all four quantities); the mass of the ground-state run is 1 to $10^{-12}$. The order-4 value of $2\times10^{-12}$ shows the accuracy of one run (the test requires it to be below $10^{-9}$); the test does not measure the order of convergence of the fourth-order scheme, because it uses one value of $h$ only. The test checks the solver (kinetic and static propagators, the kick-drift sequence) and the LHO initial state together; it does not test gravity, a time-dependent potential, or more than one dimension.

(wp-tests)=
## Tests

`tests/other/test_wave_packet_fixes.py` and `tests/other/test_packet_profile_and_inputs.py` (N = 16, a few seconds each) call `Packet` directly; the other tests reach it through `Wave_function` and `Wave_vector_class`:

| Test | Covers |
|---|---|
| `tests/other/test_lho_analytic.py` | the LHO packet and the solver against the exact solutions of the harmonic oscillator (above) |
| `tests/other/test_packet_profile_and_inputs.py` | a profile with rows in random order gives the same table, field and both soliton masses as the sorted file; invalid profiles (repeated or negative $r$, NaN, infinity, a single row) raise `ValueError`, a negative $\phi$ and every file of `schronos/solitons/` pass; NaN or infinite `momenta`/`means`, bad `h_bar_tilde`, the `dx` (one finite positive entry per dimension), `st_deviations` (finite) and `omega` checks of the LHO (and their absence for the Gaussian and blank); the profile interpolation against $\phi=e^{-r^2}$ (4001 points up to $r=6$, within $h^2/8\,\max\lvert\phi''\rvert$ with $h$ the table step) and $\int4\pi\phi^2r^2dr=(\pi/2)^{3/2}$ to $10^{-6}$; `complex128` momentum factor and Gaussian for `float32` grids |
| `tests/other/test_wave_packet_fixes.py` | the LHO packet as a NumPy array of mass 1 with the shape of the Gaussian, `Wave_vector_class(packet_type="LHO")` constructed and evolved for 3 steps; NumPy and empty `means`/`st_deviations`; `grids`; default and wrong `momenta`; Gaussian `st_deviations` zero, negative, NaN, infinite; the profile reader (no data row, bad number with line number, missing file, `pathlib.Path`, unsorted and tab-separated files accepted, a single-row file rejected with `ValueError`, the plain `float64` table, no `interp1d` warning, the profile mass equal to the `float64` trapezoidal rule); the Gaussian mass in dim 1, 2, 3 |
| `tests/other/test_wave_function_fixes.py` | `Wave_function` input checks (`means`, `st_deviations` through the packet creator; `momenta`), the profile construction used by the soliton scaling |
| `tests/other/test_sim_class_inputs.py` | a Gaussian field on the CuPy grids: shape, finite, non-zero |
| `tests/spin/test_spin_independent_fields.py`, `tests/other/test_wave_vector_fixes.py` | `momentum_propagator`: equal to 1 for zero momentum, applied exactly once, used by the components |

Not covered by a test: the phase of a Gaussian with momentum beyond the momentum factor itself, and `compute_original_soliton_mass` beyond the analytic profile $\phi=e^{-r^2}$ and the equality with the mass of `Wave_function`.

(wp-unverified)=
## Validation scope

The LHO tests exercise the ground-state default of `lin_harmonic_oscillator`, which is what `Packet` uses. Direct calls to `lin_harmonic_oscillator` can supply one quantum number per axis. The momentum tests check the initial factor. A wavenumber outside the box's Fourier modes gives a phase factor that is discontinuous across the periodic boundary.

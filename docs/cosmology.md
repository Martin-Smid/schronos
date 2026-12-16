# Comoving simulations

This experimental mode evolves waves, collisionless particles, or both in a
periodic comoving box with a flat matter plus cosmological constant background.
It requires second-order evolution and physical units with `tUnits="Gyr"`.
Gas, sinks, isolated gravity, sponges, static potentials, external density and
wave self-interactions are unsupported.

## Set the interval

Pass the background and endpoints as `cosmology=(bg, a_i, a_f)` when you
construct the simulation. Use $10^{-6} \le a_i < a_f \le 2$, where
$a=1/(1+z)$. Set `H0` in inverse Gyr. `Omega_L` defaults to `1 - Omega_m`.
The box boundaries and grid spacing are comoving lengths in `dUnits`.

```python
from schronos import Simulation_Class
from schronos.Functions.cosmology import Cosmology
from schronos.Functions.adaptive_steps import AdaptiveSteps

bg = Cosmology(Omega_m=0.3, H0=0.07158985)
a_i, a_f = 0.03, 0.04
sim = Simulation_Class(
    dim=3,
    boundaries=[(0.0, 3.0)] * 3,
    N=64,
    cosmology=(bg, a_i, a_f),
    adaptive=AdaptiveSteps(eps_a=0.02),
    m_s=1e-23,
    order_of_evolution=2,
    use_gravity=True,
    use_sponge=False,
    output_root="cosmo_out",
    sim_units={"dUnits": "Mpc", "tUnits": "Gyr", "mUnits": "Msun", "eUnits": "eV"},
)
```

Use `bg.t(a_f) - bg.t(a_i)` for elapsed cosmic time in Gyr. To specify a
duration in cosmic time, compute `a_f = bg.a(bg.t(a_i) + duration_gyr)`
within the supported interval. The integration uses $d\tau=dt/a^2$.

For fixed steps, omit `adaptive` and set `total_time = bg.tau(a_f) - bg.tau(a_i)`
and `h = total_time / n_steps` for a positive integer `n_steps`. Increase
`n_steps` if the initial wave stability check rejects `h`.

For adaptive steps, pass `adaptive=AdaptiveSteps(...)` and omit `h` and
`total_time`. The tightest applicable limit determines each step, and the
last step ends at `a_f`. With the defaults, `eps_a=0.02` caps the increase in
$\ln a$, `kinetic_safety=0.5` scales the grid's wave kinetic limit,
`phase_safety=0.5` caps the estimated potential phase change at $\pi$, and
`cfl=0.5` limits estimated particle drift to half the smallest cell width.
Use `max_step` to impose a separate cap in Gyr of $\tau$. Repeat with
tighter limits to check time-step convergence.

## Initialize the matter

The combined mean comoving density must be $\bar\rho=3H_0^2\Omega_m/(8\pi G)$.
Use `sim.G` so the result is in the simulation's mass and length units. At
initialization, the solver checks the combined wave and particle mass against
$\bar\rho$ times the comoving box volume, with a relative tolerance of $10^{-8}$.

For a scalar wave, set `psi` to $\sqrt{\rho}\,e^{i\theta}$, where $\rho$ is
its comoving density and $\theta$ is its phase. The following continues the
setup with a uniform wave of zero phase.

```python
import numpy as np
from schronos import Wave_vector_class

rho_bar = 3 * bg.H0**2 * bg.Omega_m / (8 * np.pi * sim.G)
wave = Wave_vector_class(
    simulation=sim,
    packet_type="LHO",
    means=[0.0] * sim.dim,
    st_deviations=[1.0] * sim.dim,
    momenta=[0.0] * sim.dim,
    spin=0,
    polarization_coefficients=[1.0],
    polarization_phases=[0.0],
)
wave.wave_vector[0].psi = np.full((sim.N,) * sim.dim, np.sqrt(rho_bar), dtype=complex)
sim.add_wave_vector(wave)
sim.evolve(save_every=10, diagnostics_every=10)
```

For particles, import `NBody` from `schronos.Classes.Nbody_classes.NBody` and
construct `NBody(sim, num_particles, total_mass)`. Fill `positions` with
comoving coordinates and `velocities` with canonical momentum per unit mass
$\mathbf{p}=a_i^2\,d\mathbf{x}/dt=a_i\mathbf{v}_{\rm pec}$, where
$\mathbf{v}_{\rm pec}$ is the physical peculiar velocity in `dUnits/Gyr`.
Register the system with `sim.add_baryons(particles)` before `sim.evolve()`.
In a mixed run, divide the mass budget between the wave density and particle
mass. {gh}`tests/particle/test_cosmology_particles.py` initializes a mixed
growing mode.

## Run and inspect the outputs

Run the growing-mode wave example from the repository root with
`python examples/cosmo_uldm_basic.py`. It writes a run directory under
`cosmo_out` and saves `cosmo_uldm_basic.png` in the working directory.
{gh}`examples/cosmo_uldm_basic.py`

Find `cosmology.csv` in `sim.snapshot_directory`. Its `step`, `tau`, `a` and
`t` columns give the step number, integration clock, scale factor and cosmic
age in Gyr. Fixed-step runs log the initial, diagnostic, snapshot and final
steps. Adaptive runs log every accepted step with its size `h` in Gyr of
$\tau$ and the limiting criterion `limiter`. Snapshot times use elapsed
$\tau-\tau(a_i)$. Saved density is comoving, so in 3D divide by $a^3$ for
physical density at that output.

## Gravitational coupling of particles

Collisionless particles (`NBody`, `Baryons`) are Gaussian-shaped bodies on the periodic mesh: the CIC density is convolved with
$W(k)=\exp(-\sigma^2k^2/2)$, $\sigma=0.85\,\mathrm{d}x$ along every axis (`PARTICLE_FILTER_SIGMA`), and the force grids that the particles
read are filtered by the same $W$. A mode of wavenumber $K$ therefore sources and feels the particle gravity with the transfer function

$$T(K)=W(K)^2=\exp\!\big(-\sigma^2K^2\big)\simeq 1-\Big(0.85\,\frac{K L}{N}\Big)^2 ,$$

with $L/N=\mathrm{d}x$. For the lowest mode of a box ($K=2\pi/L$) $1-T$ is $2.8\times10^{-2}$, $6.9\times10^{-3}$, $1.7\times10^{-3}$ and
$4.3\times10^{-4}$ for $N=32,64,128,256$: the effective gravity of the particles is weakened by $O(N^{-2})$, and the linear growth of the particle
density is slower by a comparable fraction. Waves, gas and sinks are not filtered. The filter is not applied with `poisson_boundary="isolated"`.
In the linear ODE of the test the gravity term is multiplied by $T(K)$. The measured density amplitude is divided by the CIC deposit factor
$\mathrm{sinc}^2(K\,\mathrm{d}x/2)$; this corrects the final measurement only, not the effect of the deposit and of the interpolation
of the force during the evolution. The residual error against the filtered ODE (about 5 times smaller than $1-T$, also $\propto N^{-2}$)
is therefore not attributed to a single operation; it was not decomposed.

{gh}`tests/other/test_cosmology_particle_convergence.py` (fixed box and initial mode, 64 particles per cell, $\Omega_m=1$ and $0.3$):
the error against the unfiltered linear theory falls as $N^{-2}$, and the filtered ODE reproduces the run several times better:

| $N$ | $1-T$ | error vs physical ODE ($\Omega_m=1$ / $0.3$) | error vs filtered ODE ($\Omega_m=1$ / $0.3$) |
|---|---|---|---|
| 32 | 2.8e-2 | 2.0e-2 / 1.6e-2 | 3.8e-3 / 2.9e-3 |
| 64 | 6.9e-3 | 5.1e-3 / 4.0e-3 | 9.8e-4 / 7.6e-4 |
| 128 | 1.7e-3 | 1.3e-3 / 1.0e-3 | 2.6e-4 / 2.0e-4 |
| 256 | 4.3e-4 | 3.4e-4 / 2.6e-4 | 8.3e-5 / 6.1e-5 |

(Adaptive steps with half the default `eps_a`; the time error is below $10^{-4}$.) Use a mesh fine enough that $1-T$ of the modes of interest
is negligible, or divide the particle contribution by $T(K)$ when comparing with linear theory.

## Resolution and recovery

Check wave phase changes between neighbouring cells, including across the
periodic boundary. They should stay well below $\pi$. The example checks the
initial state and suggests keeping the maximum near or below one radian per
cell. Its default run develops unresolved phase at late times, so check the
phase during the run and repeat with a finer mesh at fixed box size and initial
modes. Check that density features persist under refinement before interpreting
grid-aligned walls. While perturbations are small, compare long-wavelength
growth with linear theory. For modes where wave pressure is negligible, the
expected growth ratio is `bg.D(a_f) / bg.D(a_i)`.

Use [checkpoint recovery](run_modes.md) for interrupted adaptive runs.
Resume only to the original scale factor. Fixed-step comoving runs do not
support `resume()` and neither mode supports `start_new_segment()`.

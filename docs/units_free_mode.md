# Units-free mode (no gravity): oscillators, optics, lasers

With `use_units=False` the solver uses $\hbar = m = 1$ (so $\tilde\hbar = 1$) and no astrophysical units. With `use_gravity=False` the Poisson solver is skipped, and the run is the plain
Schrödinger equation $i\,\partial_t\psi = -\tfrac12\nabla^2\psi + V\psi$ (plus an optional self-interaction). The same code then solves the harmonic oscillator, paraxial optics
(time $t \leftrightarrow$ propagation distance $z$) and the nonlinear Schrödinger equation. Nothing in the solver changes; only the units and the potential are set by you.

## Minimal setup

```python
import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

L, N, h, steps = 16.0, 32, 0.01, 628
def potential(sim):                    # called once: returns an array of shape (N,)*dim
    r2 = sum(g ** 2 for g in sim.grids)
    return 0.5 * r2                    # V = |x|^2 / 2 (frequency 1)

sim = Simulation_Class(dim=1, boundaries=[(-L / 2, L / 2)], N=N, total_time=steps * h, h=h,
                       order_of_evolution=2, use_gravity=False, use_units=False,
                       static_potential=potential, output_root="schronos_output")
wv = Wave_vector_class(simulation=sim, packet_type="LHO", means=[1.0], st_deviations=[1.0],
                       momenta=[0], spin=0, polarization_coefficients=[1.0], polarization_phases=[0.0])
sim.add_wave_vector(wv)
sim.evolve(save_every=steps // 2, diagnostics_every=steps)
```

- `static_potential` is a callable `f(sim) -> array`; the value may be complex (the imaginary part absorbs).
  A zero potential is a free beam.
- Your own initial field: build the wave vector as above, then write `wv.wave_vector[0].psi = <complex array of shape (N,)*dim>` before `sim.add_wave_vector(wv)`
  (this is what the optics tests do; the amplitude is kept, not normalised).
- Snapshots: `sim.accessible_times` and `sim.wave_values[0]` list the saved times and the `.npy` files after `evolve`.
- Absorbing edge for a beam leaving the periodic box: `use_sponge=True, sponge_V0=...`.
- Kerr medium or nonlinear Schrödinger equation: `self_int_model='kerr', self_int_g=g` (`g < 0` is self-focusing), see [Self-interaction](self_interaction.md).
- `sim.strict_time_step = False` turns the time-step restriction from an error into advice (the split-step scheme is unitary; the restriction only concerns accuracy).
- Order 2 stores interior snapshots before the closing half kick of the potential; analysis code that needs synchronised snapshots applies `exp(-i h V / 2)` itself
  (see `run_solver` in {gh}`tests/ULDM/optics/optics_common.py`). Order 4 snapshots are synchronous.

## Mapping to optics

A paraxial beam $A(x_\perp, z)$ with wave number $k$ and index $n = n_0 + \delta n$ obeys $i\,\partial_z A = -\tfrac{1}{2k}\nabla_\perp^2 A - k\,(\delta n/n_0)\,A$. Measure all lengths, transverse and along $z$, in units of $1/k$ ($x' = kx$, $z' = kz$) and the solver always works with $k = 1$ (wavelength $2\pi$):

| optics | solver |
|---|---|
| propagation distance $z$ | time $t$ |
| field envelope $A$ | $\psi$ |
| intensity $\lvert A\rvert^2$ | $\lvert\psi\rvert^2$ |
| index profile | $V = -\delta n/n_0$ (a well is a region of higher index) |
| Kerr medium $\delta n = n_2 I$ | `self_int_g` $= -n_2/n_0$ |
| 1D run | planar slab (one transverse dimension) |
| 2D run | beam with two transverse dimensions |

Worked examples with exact reference solutions: [Optics and lasers](validation/optics.md), [Harmonic oscillator](validation/lho.md).

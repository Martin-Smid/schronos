(prop-class)=
# Propagators and the Poisson solver

`Propagator_Class` ({py:class}`API <schronos.Classes.Propagator_Class.Propagator_Class>`) builds the operators of the split-step scheme and
the fields the baryons feel: the kinetic and potential propagators of the ULDM wave function, the FFT Poisson solver, the potentials of the
self-interaction and of the sponge, and the force grids $-\nabla\Phi$. It advances nothing by itself: {py:class}`Evolution_Class <schronos.Classes.Evolution_Class.Evolution_Class>`
applies what it returns.

See also: [Simulation class](../simulation_class/index.md) (switches, sponge, static potential, time step), [Time evolution](../evolution_class/index.md)
(who calls the propagator and in which order, [One step](ev-one-step)), [API reference](../api.md) (autodoc).

Equations and numerical details are in [Numerics and equations](numerics_and_equations.md); FFT costs, examples, and tests are in [Performance and validation](performance_and_validation.md).

(prop-role)=
## Where it sits

```text
Simulation_Class                 Propagator_Class                      Evolution_Class
(grid, k_space, units,   -->     (operators, Poisson solver,    -->    (kick, drift, forces,
 switches, sponge)                force grids)                          order of the scheme)
```

The ULDM field obeys

$$
i\,\partial_t\psi = -\frac{\tilde\hbar}{2}\nabla^2\psi + \frac{V}{\tilde\hbar}\,\psi ,\qquad \tilde\hbar = \hbar/m ,
$$

with $V$ the potential per unit mass (kpc, Gyr, Msun by default: $\tilde\hbar$ = `h_bar_tilde` in kpc$^2$/Gyr, $V$ in kpc$^2$/Gyr$^2$). A **drift**
multiplies $\hat\psi$ by the kinetic propagator in Fourier space, a **kick** multiplies $\psi$ by the propagator of the potential in real space;
this class builds both factors and the potential $V$.

(prop-init)=
## Creation and initialization

`Simulation_Class.initialize_simulation()` creates `sim.propagator = Propagator_Class(sim)` right before `Evolution_Class`, which receives it.
`sim.propagator` is `None` before that and again after `start_new_segment`, until the next `initialize_simulation()`. The class is also
usable on its own: `Propagator_Class(sim)` needs only a constructed `Simulation_Class` (no wave function, no `initialize_simulation()`);
the [examples](prop-examples) do that.

| What | When | Values |
|---|---|---|
| **Copied** at construction, not read again | `__init__` | `dim`, `h`, `dx`, `N`, `grids`, `k_space`, `G`, `h_bar`, `h_bar_tilde`, `poisson_boundary` |
| **Read live** from the simulation | every call | `use_gravity`, `self_int_model`, `self_int_g`, `self_int_g5`, `self_int_lambda`, `sponge_potential`, `overwrite_density`, `external_density`, `c`, `mass_s` |
| **Precomputed** periodic solver arrays | `__init__` | `_poisson_denominator`, `_poisson_zero`, `_poisson_zero_index`, `_force_k` (below) |

Which value each method uses:

| Value | Copy on the propagator (`self.…`) | Live (`self.simulation.…`) |
|---|---|---|
| $\tilde\hbar$ (`h_bar_tilde`) | all methods that need it: `compute_kinetic_propagator`, `compute_static_potential_propagator`, `compute_total_propagator`, `apply_ispin_kick`, `_ispin_kappa` | not read |
| $\hbar$ (`h_bar`) | not used by any method | not read |
| $c$, `mass_s` | not copied | `_ispin_kappa` |
| $G$ | `solve_poisson` | not read |
| $h$ | `compute_kinetic_propagator`, `compute_static_potential_propagator`, `compute_total_propagator` | not read |

A change of `sim.h_bar_tilde` after the propagator is built therefore does not reach it, and all its methods keep using one value
(`tests/other/test_propagator_sources.py`).

```{note}
For fixed-step runs, the stored propagators use the time step copied at construction. Adaptive cosmological evolution builds its drift factor from the current step in its own integrator.
```

### Attributes

| Attribute | Content | Used by |
|---|---|---|
| `simulation`, `dim`, `h`, `dx`, `N`, `grids`, `k_space`, `G`, `h_bar`, `h_bar_tilde` | copies of the simulation values; with `use_units=False` the last three are 1 | `dim`, `h`, `k_space`, `G`, `h_bar_tilde`, `grids` are used by the methods; `Evolution_Class` reads `propagator.k_space` and `propagator.G` (analytic sink potential) |
| `_poisson_denominator` | $k^2$ of the half spectrum (last axis `N // 2 + 1`), `float64`, shape `(N,)*(dim-1) + (N//2+1,)`, with 1 at the zero mode | `solve_poisson` |
| `_poisson_zero` | boolean mask of the zero mode (one cell, the cell with $\mathbf k = 0$) | `solve_poisson` |
| `_poisson_zero_index` | cached index of the periodic zero mode | `solve_poisson` |
| `_isolated_green_k` | padded free-space kernel spectrum, computed on the first isolated solve | `solve_poisson` |
| `_force_k` | list of `dim` arrays $-i k_j$ of the half spectrum, `complex128`; the Nyquist wavenumber of the derivative axis is 0 for even `N` | `compute_force_grids_from_potential` |

The propagators and potentials that the methods return are not stored on the object; `Evolution_Class` keeps its own dictionaries
(`kinetic_propagators`, `static_propagators`).

### `use_units=False`

`setup_units` of the simulation already sets `h_bar = h_bar_tilde = G = c = mass_s = 1`; the constructor of `Propagator_Class` sets its own
`h_bar`, `h_bar_tilde` and `G` to 1 again. The grid and $k^2$ do not depend on the units, so $\tilde\hbar = G = 1$ is all that changes in the
formulas. The self-interaction couplings are code-unit numbers (with `use_units=False` $\kappa=\lambda/4$, see [Self-interaction](prop-self-int)).

(prop-methods)=
## Methods

| Method | Returns | Details |
|---|---|---|
| `compute_kinetic_propagator(time_factor=1)` | $\hat K(\mathbf k)$, `complex128`, shape `(N,)*dim` | [Kinetic propagator](prop-kinetic) |
| `compute_static_potential_propagator(potential_function, time_factor=1)` | $S(\mathbf x)$, `complex128`, with the shape of the array that `potential_function` returns (a scalar gives a 0-d array); a grid-shaped array of ones for `None` | [Static potential](prop-static) |
| `solve_poisson(density, use_external=True)` | $\Phi$, `float64`, shape of `density` | [Poisson solver](prop-poisson) |
| `compute_gravity_potential(density, use_external=True)` | the same, zeros (no FFT) if `use_gravity=False` | [Poisson solver](prop-poisson) |
| `compute_force_grids_from_potential(potential)` | `ForceGrids` (a tuple `(Fx, Fy, Fz)`, `float64`, $\mathbf a=-\nabla\Phi$); `.for_particles()` gives the grids filtered with $W$ for the N-body particles (periodic gravity with particles attached, else the grids themselves) | [Force grids](prop-forces) |
| `smooth_particle_density(densities)` | sum of the CIC densities of the particle components convolved with $W(\mathbf k)=\exp(-\sigma^2k^2/2)$, $\sigma=0.85\,\mathrm dx$ (identity sum for isolated gravity) | [Force grids](prop-forces) |
| `compute_self_interaction_potential(psi)` | real $V_\mathrm{int}$ of models 1 and 3, `float64` | [Self-interaction](prop-self-int) |
| `apply_ispin_kick(wave_functions, dt)`, `compute_self_interaction_energy(wave_functions)` | in-place exact vector kick of model 2; $U_\mathrm{self}$ | [Self-interaction](prop-self-int) |
| `compute_sponge_potential()` | `sim.sponge_potential` (`complex64`) or zeros (`complex128`) | [Sponge](prop-sponge) |
| `compute_total_potential(psi, density, include_static=False, extra_potential=None, gravity_potential=None)` | $V$ = gravity + extra + self-interaction + sponge | [Assembly](prop-potentials) |
| `compute_total_propagator(density, psi=None, first_step=False, last_step=False, time_factor=1, extra_potential=None, gravity_potential=None)` | $P=\exp(-i\Delta t V/\tilde\hbar)$, `complex128` | [Total propagator](prop-total-propagator), potential in [Assembly](prop-potentials) |

(prop-when)=
## What is computed when

The table describes fixed-step evolution.

| Quantity | When | Where it lives |
|---|---|---|
| half-spectrum $k^2$ denominator, zero-mode mask, $-ik_j$ | once, `Propagator_Class.__init__` | `_poisson_denominator`, `_poisson_zero`, `_force_k` |
| kinetic propagators | once per run, `Evolution_Class._calculate_coefficients_and_propagators`: 1 array (order 2, key `full`), 2 (order 4, keys `t1`, `t2`), 4 (order 6, keys `v1` ... `v4`) | `Evolution_Class.kinetic_propagators`; the drift reads them |
| static propagators | once per run, only with `static_potential`: one for every kick coefficient, with both edge factors 1.0 and 0.5 only in order 2, i.e. 2 arrays (order 2), 3 (order 4, keys `v0`, `v1`, `v2`), 4 (order 6, keys `t1` ... `t4`); `static_potential` is evaluated once for each | `Evolution_Class.static_propagators`, keys `(label, edge_factor)` |
| gravity potential | every kick (one Poisson solve, shared by all wave functions); extra solves in the energy record, the sponge bookkeeping, the gas refresh and the time-step check | not stored by the propagator |
| total potential and total propagator | every kick, once (once per wave function with a diagonal self-interaction) | `psi` is multiplied, the array is not kept |
| force grids | every step with baryons (order 2: once, plus once more for sinks without the sink potential, plus once more with `baryon_time_centered_force`); every kick for orders 4 and 6 | passed to the baryonic `drift` |

Orders 4 and 6 build no edge-factor 0.5 static propagators because their kicks never use them (the edge flags are false there,
`_evolve_order_4`, `_evolve_order_6`). The kinetic propagator of every order is applied with the $h$ the propagator had at construction.

(prop-switches)=
## Switches

| Switch | Effect on `Propagator_Class` |
|---|---|
| `poisson_boundary` | `"periodic"` by default. Set to `"isolated"` before initialization for free-space gravity and finite-difference forces ([Poisson solver](prop-isolated)). |
| `use_gravity=False` | `compute_gravity_potential` returns zeros (no FFT); `solve_poisson` and `compute_force_grids_from_potential` still work when called directly |
| `add_external_density(rho)` | `overwrite_density=True`: the Poisson solves for the simulation's density (kick, time-step check) use `rho` instead of their argument; the sponge bookkeeping and `Diagnostics` pass `use_external=False` and solve for their argument ([Poisson solver](prop-poisson)) |
| `self_int_model`, `self_int_g`, `self_int_g5`, `self_int_lambda` | models 1, 3: $V_\mathrm{int}$ is added to the kick potential; model 2: separate vector kick; read live (the next kick sees a change) |
| `use_sponge`, `sponge_V0` | `sim.sponge_potential` is not `None`: it is added to the kick potential; read live at every kick |
| `static_potential` | adds the static propagators (above); the potential is not part of `compute_total_potential` |
| `use_units=False` | $\tilde\hbar = G = \hbar = 1$ in the formulas |
| `dim` | `k_space` has `dim` components; $k^2$, the Poisson solver and the kinetic propagator use all of them; `compute_force_grids_from_potential` differentiates along the first `dim` axes and returns zero arrays for the rest |

## Pages

```{toctree}
:maxdepth: 2

numerics_and_equations
performance_and_validation
```

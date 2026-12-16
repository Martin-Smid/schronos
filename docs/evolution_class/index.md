(ev-class)=
# Time evolution

`Evolution_Class` ({py:class}`API <schronos.Classes.Evolution_Class.Evolution_Class>`) is the time loop behind
`Simulation_Class.evolve()`. It advances the ULDM wave functions and all baryonic components step by step, books energies, decides what is
written to disk and when, and returns the final wave functions. Output files are written by the
{py:class}`Scribe <schronos.Classes.Scribe_Class.Scribe>`, energies are computed by the
{py:class}`Diagnostics <schronos.Classes.Diagnostics_Class.Diagnostics>`, the FFT propagators and the Poisson solver belong to the
{py:class}`Propagator_Class <schronos.Classes.Propagator_Class.Propagator_Class>`.

See also: [Simulation class](../simulation_class/index.md) (configuration, restart, checkpoints), [Propagators and the Poisson solver](../propagator_class/index.md),
[Sink formation](../sink_formation.md),
[Rotation curves](../rotation_curves.md), [API reference](../api.md) (autodoc).

How the claims on these pages were checked (short runs, tests, unverified items) is collected in
[Performance and validation](performance_and_validation.md). None of the runs is evidence of convergence at production resolution.

## Quick reference

| I want to … | Look at |
|---|---|
| know what happens in one step, in which order | [One step](ev-one-step) |
| choose `save_every` / `diagnostics_every` | [Schedules](ev-schedules) |
| find out which file holds what | [Output files](ev-output-files) |
| interpret `energy.csv` | [Energy diagnostics](ev-energy-diagnostics) |
| know what a run costs and what is optional | [Cost](ev-cost) |
| call kick, drift, energies or forces myself | [Using the pieces directly](ev-pieces) |
| restart, continue | [Restart behaviour](ev-restart) and [Simulation class](sim-restart) |

(ev-what-a-run-does)=
## What a run does

The loop and schedules below describe fixed-step runs. [Comoving evolution](../cosmology.md) covers the fixed-step cosmology variations and the separate adaptive comoving integrator.

`Simulation_Class.evolve(save_every=None, start_step=0, diagnostics_every=3)` runs the following.

1. `initialize_simulation()` **only if needed** (no evolution exists yet, or the previous run on this object has finished):
   collect wave functions, build `Propagator_Class` and `Evolution_Class` (with `Scribe` and `Diagnostics`), check the time step, resolve
   sink thresholds. See [Initialization and repeated calls](ev-init).
2. `Evolution_Class.evolve(wave_functions, save_every, start_step, diagnostics_every)`: create the run folder, save the initial state
   and the first energy record (fresh run), loop over the steps, save the final state, write the closing files and, for non-comoving runs, a final checkpoint.
3. Store `combined_psi`, `wave_values`, `snapshot_directory`, `accessible_times`, `current_step = num_steps`,
   `current_time = num_steps * h` on the simulation and return the wave functions.

(ev-return-values)=
### Return values

| After `sim.evolve()` | Value |
|---|---|
| return value, `sim.combined_psi` | the list of `Wave_function` objects (one per component), the same objects as `sim.wave_functions` |
| `wf.psi` | CuPy array on the GPU, `complex128`, shape `(N,) * dim`: the final evolved state, including the closing half kick |
| `sim.accessible_times` | saved times: starts with the integer `0`, then the float time of every snapshot, e.g. `[0, 0.004, 0.008, 0.01]` |
| `sim.wave_values` | per component, the list of its snapshot file paths (same order as `accessible_times`) |
| `sim.snapshot_directory` | run folder `<output_root>/simulation_<YYYYmmdd_HHMMSS_microseconds>` |
| `sim.current_step`, `sim.current_time` | Accepted step count and elapsed time. The fixed-step clock uses `num_steps * h`. The adaptive clock uses elapsed comoving time. |

```{note}
These attributes are set by `Simulation_Class.evolve` (and `resume`); calling `sim.evolution.evolve(...)` directly returns the wave
functions but leaves them unset (the data is then on `sim.evolution.scribe`).
```

**GPU memory after the call.** Live objects keep their arrays: all `wf.psi`, the baryonic components, `sim.grids`, `sim.k_space`,
`sim.sponge_potential`, the propagators of `sim.evolution` and `sim.evolution.static_potential_field`. At the end the CuPy memory pool
returns *unused cached* blocks (`free_all_blocks`); arrays still referenced by `sim` stay allocated until the simulation object is deleted.

(ev-config)=
## Configuration

### Run parameters

| Parameter of `evolve()` | Default | Meaning |
|---|---|---|
| `save_every` | `None` → `max(1, num_steps // 5)` for fixed steps, 20 for adaptive steps | For the fixed-step loop, snapshot, radial profile, rotation curves and (non-comoving only) checkpoint when `(step + 1) % save_every == 0`. `1` saves every step. Values below 1 are clipped to 1. |
| `diagnostics_every` | `3` | Energy record when `(step + 1) % diagnostics_every == 0`, independent of snapshots. Clipped to at least 1. |
| `start_step` | `0` | First loop index. `0` = fresh run; `> 0` is used by `resume()` only, do not set it yourself. |

### What else acts in the loop

These are properties of the simulation, documented in [Simulation class](../simulation_class/configuration.md). Some are read from `sim` live, at every step
(or every Poisson solve); others are fixed when `initialize_simulation()` builds the evolution engine and propagator, so changing them afterwards has no
effect (see [Initialization and repeated calls](ev-init)). The column *Read* says which.

| Setting | Read | Effect in the loop |
|---|---|---|
| `order_of_evolution` | at initialization | 2, 4 or 6, see [Order 2](ev-order2) and [Orders 4 and 6](ev-order46). With gas only 2 is allowed. |
| `use_gravity`, `add_external_density` | live (every Poisson solve) | Poisson potential of the density: zero, or from the fixed external density. |
| `static_potential` | at initialization | In the ψ kick, and added to the environment potential of all baryon forces. |
| `use_sponge`, `sponge_V0` | live (propagator reads `sim.sponge_potential`) | Absorbing factor in the ψ kick; the removed energy is booked into `E_diss`. |
| `sink_formation` | at initialization (thresholds resolved there) | Formation check before every step, see [The loop](ev-loop). |
| `sim.sink_accretion`, `sim.sink_accretion_uldm`, `sim.sink_merging` | live (every step) | Sink hooks before every step, see [The loop](ev-loop). |
| `sim.baryon_time_centered_force` | live (every step) | Time-centred force for particles and sinks (default `True`) in non-comoving order-2 runs, see [Time-centred force](ev-time-centred). |
| `save_max_vals` | at initialization | Maximum of the total density per step, `max_values.csv`. |

## Contents

```{toctree}
:maxdepth: 2

integration
api
outputs_and_diagnostics
performance_and_validation
```

| Page | Contents |
|---|---|
| [Integration](integration.md) | split-step scheme, call order of one step, orders 2, 4, 6, time-centred force |
| [API and restart](api.md) | initialization, repeated `evolve()`, using the pieces directly, restart behaviour |
| [Outputs and diagnostics](outputs_and_diagnostics.md) | schedules, output files, `energy.csv`, `run_config.json`, energy definitions |
| [Performance and validation](performance_and_validation.md) | FFT counts, wall time, evidence behind the claims, source pointers |

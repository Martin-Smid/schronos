(ev-init)=
# API and restart

## Initialization and repeated calls

`Simulation_Class.evolve()` calls `initialize_simulation()` only when no evolution exists yet, or when the previous run on this object has finished (or
an initialization was interrupted by an error). `initialize_simulation()` followed by `evolve()` therefore initializes once: the objects built by the
first call are the ones the run uses, the time-step check and the sink thresholds are not repeated, and anything changed on `sim.evolution` or
`sim.evolution.scribe` in between (for example `scribe.output_root`) takes effect. `sim.evolution` stays available after the run.

```{warning}
The objects built by `initialize_simulation()` read some attributes of the simulation only when they are built: `order_of_evolution`,
`h`, `static_potential`, `sink_formation` and baryonic components added later are not passed on to an `Evolution_Class` that already exists. Set
them before `initialize_simulation()`, or call it again (it rebuilds everything). `use_sponge` and `sponge_V0` are the exception: the propagator
reads `sim.sponge_potential` live, and assigning either attribute rebuilds it.
```

Calling `sim.evolve()` again after a finished run builds a new `Evolution_Class` (the old one remembers its last checkpoint step and would skip the
final checkpoint): the wave functions and baryons hold the final state, so the new run continues from it, counts time from 0, writes a **new**
run folder and opens with a half kick, as `start_new_segment` does with unchanged physics. `E_total` and `E_tot_cons` of its first record equal the last
record of the previous run, `sim.E_diss_sponge_total` carries on, and `sim.accessible_times` lists only the new run.

(ev-use-gravity-sinks)=
## `use_gravity=False` and sinks

`use_gravity=False` removes all gravity: the Poisson potential of the density and the analytic sink potential
(`_compute_sink_potential_analytic_kspace` returns zero, so `max|phi_grav| = 0` and `max|phi_sink| = 0`). ψ, particles and gas feel nothing from
the sinks, and the sink terms of `W` (`W_s_self`, `W_cross`) are zero; the sink density still feels `static_potential`. The direct sink-sink pair
force of `SinkNBody` and its pair-energy bookings are zero as well (see [SinkNBody](../sink_nbody_class/index.md)).

With sinks present and `use_gravity=True`, `Evolution_Class` checks the phase step every `PHASE_CHECK_EVERY` = 10 steps in `_compute_gravity_fields`: if
$h\,\max|\phi_\mathrm{grav}+\phi_\mathrm{sink}+\phi_\mathrm{static}|/\tilde\hbar$ exceeds the limit of `Simulation.check_time_step_restriction` (`h` > $\pi\tilde\hbar/\max|\phi|$)
it prints one warning per run with the step number and goes on (no error, results unchanged).

(ev-pieces)=
## Using the pieces directly

After `sim.initialize_simulation()` the objects of the loop can be used without `evolve()`. `wf.psi` must be a CuPy array (`evolve` converts it at its start).

| Call | Use | Notes |
|---|---|---|
| `sim.evolution.diagnostics.compute_energy(wave_functions, total_density, t)` | energy components as a dict: `K_total`, `W`, `U_iso`, `K_flow`, `U_quantum`, `K_baryons`, `W_self`, `W_static`, `E_diss` | no file access; `E_total = K_total + W + U_iso`; compare with the logged row for the same synchronized state and time |
| `sim.evolution.diagnostics.compute_radial_profile(total_density, ix, iy, iz)` | `(bin_centers, rho_avg)` around a cell | no file access |
| `sim.evolution.diagnostics.compute_rotation_curves(...)` | generator of rotation-curve data of the baryonic components | no file access (not verified outside the loop) |
| `sim.propagator.compute_gravity_potential(density)` | Poisson potential of any density grid | honours `use_gravity` and `add_external_density` |
| `sim.propagator.compute_force_grids_from_potential(phi)` | $(F_x, F_y, F_z) = -\nabla\phi$ by FFT | |
| `sim.evolution._compute_total_density(wave_functions)` | $\sum_i \lvert\psi_i\rvert^2$ plus non-sink baryons | private name |
| `sim.evolution._kick_all_wave_functions(wave_functions, density, is_first, is_last)` | one order-2 ψ kick (`h`, or `h/2` if either flag is true), in place; returns $(\phi_\mathrm{grav}, \phi_\mathrm{sink})$ | private name; books the sponge energy if a sponge is on |
| `sim.evolution._drift_all_wave_functions(wave_functions)` | one ψ drift of length `h` | private name |
| `sim.evolution.compute_total_energy(...)`, `sim.evolution.scribe.*` | as in the loop | **write into the run folder**, which exists only after `Scribe.setup_directories` |

The kick and drift calls reproduce the order-2 evolution of pure ULDM without `evolve()` (N = 16, 5 steps: bitwise identical to `evolve`):

```python
ev = sim.evolution
for step in range(sim.num_steps):
    rho = ev._compute_total_density(sim.wave_functions)
    ev._kick_all_wave_functions(sim.wave_functions, rho, step == 0, False)
    ev._drift_all_wave_functions(sim.wave_functions)
rho = ev._compute_total_density(sim.wave_functions)
ev._kick_all_wave_functions(sim.wave_functions, rho, False, True)       # closing half kick
```

```{note}
Baryons are not advanced by these calls (that part of the step is inside `_evolve_order_2`). Names starting with an underscore are not a stable interface.
```

### Forces from a density snapshot

`compute_force_grids_from_potential` takes a potential, so a density goes through the Poisson solver first:

```python
import numpy as np, cupy as cp
rho = cp.asarray(np.load(f"{run}/baryons_snapshot_at_time_0.002000.npy"))   # (N,)*dim, float64, mass/volume
phi = sim.propagator.compute_gravity_potential(rho)
Fx, Fy, Fz = sim.propagator.compute_force_grids_from_potential(phi)          # a = -grad(phi) on the grid
```

These grids are the force on waves, gas and sinks. The N-body particles of a periodic run read the Gaussian-filtered grids, `forces.for_particles()`, of the potential
of the density that went through `sim.propagator.smooth_particle_density` ([Gravity of the particles](nb-gravity)); the filtered grids exist only while `NBody` components are registered.

```{warning}
`compute_gravity_potential` honours `use_gravity` and `add_external_density`: with `use_gravity=False` it returns zero, and with an external density it
returns the potential of that fixed density, in both cases independent of the `rho` you pass. The example gives the force of the snapshot only with
`use_gravity=True` and no external density.
```

`baryons_snapshot_*` sums all baryonic systems including gas and sinks, and contains no ψ; use `total_density_snapshot_*` for the force of everything.
The grid force of a sink deposit differs from the force the loop applies to sinks (analytic, smoothed potential).

(ev-restart)=
## Restart behaviour

Adaptive comoving runs resume from an accepted step before the original endpoint. They write the restored snapshot and energy in a new run folder by default. Fixed-step comoving runs have no restart checkpoints. See [Comoving restarts](../run_modes.md#comoving-runs).

For a non-comoving fixed-step restart through `Simulation_Class.resume`, `Evolution_Class.evolve` starts at `start_step > 0`. See [Run modes and restarts](../run_modes.md).

- no new folder, no initial snapshot, no initial energy record, no initial `max_locations.txt` row, no initial radial profile and no initial `max_values` entry;
- `simulation.snapshot_directory` is required; the paths of the output files are set to that folder; the `Scribe` state (`accessible_times`,
  `wave_values`, `energy_log`, max values) is restored from the checkpoint;
- `total_density` is recomputed from the restored ψ and baryons; order 2 begins the next step with a full kick;
- `run_config.json` gets a new `lifecycle` entry with `mode: "resume"`; `E_diss_sponge_total` and `SinkNBody.E_diss_uldm_total` come back with the checkpoint.

```{warning}
The text files (`energy.csv`, `max_locations.txt`, `rotational_velocity.dat`, `particle_trajectory.csv`) are opened in append mode and are never truncated.
In the folder of the original run (default) rows of the steps after the checkpoint are appended again, so rows that the first run already wrote are present
twice. In a new `output_directory`, `Scribe.write_missing_headers` writes the header of each of these four files at the start if the file does not exist
yet (same header constants as `Scribe.setup_directories`). `energy.txt` and `metadata.txt` are rewritten at the end from the restored `Scribe` state,
so they list each time once.
```

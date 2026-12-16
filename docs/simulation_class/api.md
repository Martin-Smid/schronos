# Public API

Autodoc of all classes: [API reference](../api.md). This page describes behaviour and gotchas of the public methods of
`Simulation_Class`. Restart methods (`from_checkpoint`, `resume`, `start_new_segment`) are in [Run modes and restarts](sim-restart).

(sim-add-wave-vector)=
## `add_wave_vector(wave_vector)`

Adds a ULDM field. Returns `None`. Accepts:

- a `Wave_vector_class` instance (the normal case), or
- a `list` of `Wave_function` objects, appended to `sim.wave_functions` **as they are**, without summation or type validation.

A single `Wave_function` outside a list is not accepted. Any error while adding is re-raised as `ValueError`.

A spin-s vector has 2s+1 components, each propagated as a separate wave function. **Vectors of the same spin are summed component by
component** (coherent superposition, `psi +=` in place on the first vector, whose component objects stay shared with the
`Wave_vector_class` you passed); vectors of different spin stay separate.

| Added before initialization | Wave functions in the run |
|---|---:|
| spin 0 | 1 |
| spin 0 + spin 0 | 1 (summed) |
| spin 0 + spin 1 | 4 |
| 3 × spin 1 | 3 (summed) |

- Overlapping vectors interfere, so the total mass is **not** the sum of the masses, and the relative phase matters. Each vector gets a
  random polarization coefficient and phase unless `random_seed`, `polarization_coefficients` or `polarization_phases` are given.
- Wave functions are collected into `sim.wave_functions` only in `initialize_simulation()`; add everything that should be combined before.
- `desired_soliton_mass` rescaling happens only if `packet_type` is an existing file **and** `use_units=True`.
- The `mass` argument of the wave function is ignored; the particle mass is `m_s` of the simulation.

(sim-add-baryons)=
## `add_baryons(baryonic_system)`

Accepts `Baryons`, `Fluid`, `SinkNBody`, or a list of them; returns `None`. Other types raise `TypeError`. The object must have been
**created with this simulation** (it keeps references to its grid, units and propagators), otherwise `ValueError`. The method keeps the supplied instances. Use one `SinkNBody` system per simulation. Only collisionless `NBody` systems can be attached in comoving mode.

(sim-add-external-density)=
## `add_external_density(external_density)`

Replaces the density that sources gravity by a fixed array in physical runs (sets `sim.external_density` and `sim.overwrite_density = True`). Every Poisson
solve then uses the supplied array as its source. Returns `None`.

Nothing is validated; the array must be:

- a **CuPy** array (the solver calls `cp.mean` and `cp.fft.rfftn`),
- of shape `(N,) * dim`,
- real, in mass/volume units (potential −4πG ρ_k / k²); periodic gravity subtracts the mean,
- fixed in time. It is saved in checkpoints and restored by `from_checkpoint`.

(sim-initialize)=
## `initialize_simulation()`

Collects pending wave vectors into `sim.wave_functions` (skipped when `is_restart`), creates `sim.propagator` and `sim.evolution` (which
owns the `Scribe` and `Diagnostics`), runs the [time-step check](sim-time-step) with the initial gravitational potential and, if
`sink_formation` is set, resolves thresholds and enables formation. Returns `None`.

You do not need to call it; `evolve()` does. It exists so you can modify the created objects before the run. `sim.evolve()` then reuses
them instead of building new ones:

```python
sim.initialize_simulation()
sim.evolution.scribe.output_root = "my_runs"          # must come before the run starts
sim.evolve(save_every=50)                              # keeps sim.evolution; sets combined_psi, snapshot_directory, ...
```

Calling `sim.evolution.evolve(sim.wave_functions, save_every=50)` directly (the pattern of `tests/spin/spin_gravity_comparison.py`) also
works, but then `combined_psi`, `snapshot_directory`, `accessible_times`, `current_step` and `current_time` are **not** set on the
simulation. A `Scribe.output_root` override is not stored in checkpoints; for the output location alone, pass `output_root=` to the
constructor.

(sim-evolve)=
## `evolve(save_every=None, start_step=0, diagnostics_every=3)`

Builds the evolution engine when needed, integrates the system and returns the list of final `Wave_function` objects. For fixed-step runs, `current_time` is `num_steps * h`. For adaptive runs it is elapsed comoving time, and `current_step` counts the accepted steps.

| Parameter | Meaning |
|---|---|
| `save_every` | Snapshot cadence in steps. `None` selects `max(1, num_steps // 5)` for fixed steps and 20 for adaptive steps. |
| `start_step` | Internal argument used by `resume()`. |
| `diagnostics_every` | Energy record cadence in steps, independent of snapshots. |

For a completed physical run, call [`start_new_segment()`](sim-start-new-segment) before evolving further.

(sim-get-wave-function)=
## `get_wave_function_at_time(time)`

Returns the saved wave function (sum of all components) at the nearest saved time, by delegation to `Evolution_Class.get_wave_function_at_time`.
Raises `ValueError` before the evolution engine exists. See [Validation](sim-validation).

(sim-enable-sink)=
## `enable_sink_particle_formation(**cfg)`

Merges `cfg` into the stored sink configuration, validates keys, resolves automatic thresholds and applies the configuration at once if
the evolution engine exists. Returns `None`. See [Sink formation and accretion](sim-sink-formation).

(sim-output)=
## Simulation state and output

| Attribute | Meaning |
|---|---|
| `grids` | List of `dim` **CuPy** coordinate arrays, shape `(N,) * dim`, `indexing="ij"`. Use `cp.asnumpy` for NumPy code. |
| `dx` | List of per-axis spacings. |
| `dV` | Cell volume. |
| `wave_vectors` | Pending wave components grouped by spin (before initialization). |
| `wave_functions` | `Wave_function` objects used for evolution (filled by `initialize_simulation`). |
| `baryonic_matter` | Attached `Baryons`, `Fluid`, `SinkNBody` (including sinks formed during the run). |
| `propagator` | `Propagator_Class` (FFT propagators, Poisson solver); `None` before initialization. |
| `evolution` | `Evolution_Class` (time loop); `None` before initialization. Owns `scribe` (output) and `diagnostics` (energies). |
| `combined_psi` | Final wave-function **list** returned by `evolve()`. |
| `snapshot_directory` | Run output folder. |
| `accessible_times` | Saved snapshot times. |
| `wave_values` | Wave output metadata from the `Scribe`. |
| `current_step`, `current_time` | Endpoint after `evolve()` (see [`evolve()`](sim-evolve)). |

### Output files

Run folders are `<output_root>/simulation_<timestamp>`, created when the evolution starts. Energies go to `energy.csv`.
With `save_max_vals=True`, the maximum total density is recorded every step and `max_values.csv` is rewritten with every energy record
and at the end. `max_locations.txt` (position of the density maximum, any `dim`) is written regardless of the flag.
See [Checkpoints](sim-checkpoints) for restart files and [Evolution](../evolution_class/index.md) for runtime output.

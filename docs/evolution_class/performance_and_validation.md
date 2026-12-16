(ev-cost)=
# Performance and validation

## Cost

Counts below assume a 3D periodic box. The kinetic energy uses Parseval’s theorem on the transforms of the field and the square root of its density.
A Poisson solve is one `rfftn` + one `irfftn` of the real density ([Propagators](../propagator_class/numerics_and_equations.md)); the transforms of ψ are complex
(`fftn` / `ifftn`). The numbers below are `rfftn` / `irfftn` and `fftn` / `ifftn`.

| Operation | `rfftn` / `irfftn` | `fftn` / `ifftn` |
|---|---|---|
| ψ kick (Poisson solve, shared by all components) | 1 / 1 | 0 / 0 |
| ψ drift, per wave function | 0 / 0 | 1 / 1 |
| force grids $-\nabla\Phi$ (`compute_force_grids_from_potential`, 3D) | 1 / 3 | 0 / 0 |
| energy record, one wave function (kinetic energy and one Poisson solve) | 1 / 1 | 2 / 0 |
| energy record, extra per wave function | 0 / 0 | 2 / 0 |
| sponge, extra per kick (`_book_sponge_energy`, no sinks) | 1 / 1 | 2 / 0 |
| analytic sink potential, extra per kick and per record | 0 / 0 | 0 / 1 |

| Configuration | `rfftn` / `irfftn` and `fftn` / `ifftn` per interior step | total (as with complex transforms) |
|---|---|---|
| order 2, ULDM only | 1 / 1 and 1 / 1 | 2 / 2 |
| order 2, particles, frozen force (`baryon_time_centered_force = False`) | 2 / 4 and 1 / 1 | 3 / 5 |
| order 2, particles, time-centred force (default) | 4 / 8 and 1 / 1 | 5 / 9 |
| order 2, ψ + sinks, ordinary step | 4 / 8 and 4 / 2 | 8 / 10 |
| order 2, ψ + sinks, phase-check step | 4 / 8 and 7 / 3 | 11 / 11 |
| order 2, sponge, no baryons | 2 / 2 and 3 / 1 | 5 / 3 |
| order 4, ULDM only | 5 / 5 and 4 / 4 | 9 / 9 |
| order 6, ULDM only | 7 / 7 and 8 / 8 | 15 / 15 |

The [A100 sink benchmark](../sink_nbody_class/performance_and_validation.md) counted 18 transforms on ordinary steps and 22 on phase-check steps with the default time-centred force and `smooth_force=True`. The trial drift adds three forward transforms of the environment force and one inverse transform for the predicted sink potential.

With periodic gravity and `NBody` components the Gaussian filter adds 1 / 1 per evaluation of the total density (two per order-2 step with the time-centred force) and 0 / 3 per force-grid evaluation (two): +2 / +8 per step ([Gravity of the particles](nb-gravity)); the rows above do not include it. The unfiltered force grids (0 / 3 per evaluation) are built only when a gas component reads them (`Evolution_Class._plain_forces_needed`); with particles and no gas they are skipped, so compared with a run without the filter the particles then add +2 / +2 per order-2 step (measured for psi + Baryons: 6 `rfftn` and 10 `irfftn` per step against 4 and 8 without the filter; with a Fluid 16 `irfftn`; `tests/particle/study_particle_filter_cost.py`).

The totals equal the numbers of the complex-transform version; the real transforms process only the half spectrum. The last step of an order-2 run has one more kick
(+1 / +1 in `rfftn` / `irfftn`; with sinks +1 / +2 in total). For one wave function alone an energy record adds three forward transforms and one inverse. See the table above for additional components.
Orders 4 and 6 with baryons add the force grids at each of their 5 or 7 kicks, and more than one wave function adds per-component terms (both derived
from the code, not counted).

### Configurable, optional and always executed

Configurable frequency (cannot be switched off: `diagnostics_every` and `save_every` are clipped to at least 1, and the `t = 0` record and snapshot and the final
checkpoint are always written): energy records (`diagnostics_every`); snapshots, checkpoints, radial profile and rotation curves (`save_every`).
Optional: `save_max_vals`; the sponge; the time-centred force; `static_potential`; the sink switches. Every step regardless of options: one
`_compute_total_density`, one density-maximum search (an `argmax` with a host read; the `max_locations.txt` row is built on the host and
written at save steps) and the progress bar. The sink propagator is applied only when a sink system exists, and zero self-interaction and sponge grids are
not added to the kick potential when those features are off.

### Wall time per step

`Evolution_Class.evolve` only; N = 32, 40 steps, one soliton, order 2, no baryons, RTX 3070 notebook, best of six runs (2026-11-23).

```{warning}
Values scatter by 1–2 ms between sessions, `save_every=1` also depends on the disk, and small grids are dominated by launch and host-sync
latency, so do not extrapolate.
```

| Setting | ms / step |
|---|---|
| `diagnostics_every=1000, save_every=1000` (baseline; one record at `t = 0`) | 15.8 |
| `diagnostics_every=3` (default) | 20.1 |
| `diagnostics_every=1` | 28.7 |
| `save_every=10` | 19.6 |
| `save_every=1` (snapshot, profile, checkpoint every step) | 58.5 |
| `use_sponge=True` | 20.4 |
| `save_max_vals=True` | 15.8 |

(ev-validation)=
## Validation status

The recorded measurements cover fixed-step, non-comoving runs. The repository tests listed below cover individual behaviors.

| Marker | Meaning |
|---|---|
| **[run]** | confirmed by a short run (N = 16–32, at most 40 steps, RTX 3070 notebook) |
| **[test: `name`]** | covered by the named test in `tests/` |
| **[unverified]** | no numerical validation reported |

None of the runs are evidence of convergence at production resolution.

| Statement (page) | Evidence |
|---|---|
| Saved times, e.g. `accessible_times = [0, 0.004, 0.008, 0.01]` ([Index](index.md)) | **[run]** |
| State at interior times: \|ψ\|² equal to 3e-17, phase differs by 0.016 of the maximum after 5 steps (N = 16); a manual half kick reproduces the final state of a 5-step run ([Integration](integration.md)) | **[run]** |
| Time-centred force ([Integration](integration.md)) | **[test: `tests/particle/test_particle_time_centered_force.py`]** |
| Interior order-2 energy synchronization | **[test: `tests/other/test_energy_log_synchronised.py`]** |
| Adaptive comoving stepping and restart | **[test: `tests/other/test_cosmology_adaptive.py`]** |
| Gas with order ≠ 2 raises `ValueError` before the loop ([Integration](integration.md)) | **[run]** |
| Pure ULDM with orders 4 and 6 starts and finishes ([Integration](integration.md)) | **[run, N = 16, 10 steps]**; accuracy for baryons not claimed |
| Kicks and drifts of the order 4 and 6 coefficients each sum to 1; coefficient values | obtained by running `_calculate_coefficients_and_propagators` |
| Repeated `evolve()` after a finished run: new `Evolution_Class`, new folder, half kick, energies continue ([API](api.md)) | **[run]** |
| `use_gravity=False`: `max\|phi_grav\| = 0`, `max\|phi_sink\| = 0`, no force on a particle, `W_s_self = W_cross = 0` ([API](api.md)) | **[test: `tests/sink/test_sink_gravity_off.py`]** |
| Runtime phase-step warning with a heavy compact sink: one warning per run with the step number; none for a light sink, without a sink or with `use_gravity=False`; the static potential counts in the estimate ([API](api.md)) | **[test: `tests/other/test_time_step_sink_runtime_warning.py`]** |
| `use_gravity=False`: the time-centred predictor is skipped, results bitwise equal to the frozen force ([Integration](ev-time-centred)) | **[test: `tests/other/test_time_centered_force_no_gravity.py`]** |
| `compute_energy` equals the last row of `energy.csv` ([API](api.md)) | **[run]** |
| `compute_rotation_curves` outside the loop ([API](api.md)) | **[unverified]** |
| Manual kick/drift loop (N = 16, 5 steps) is bitwise identical to `evolve` ([API](api.md)) | **[run]** |
| Forces from a density snapshot ([API](api.md)) | **[run, N = 32]** |
| Restart appends duplicate rows to the text files in the original folder; `energy.txt` and `metadata.txt` list each time once ([API](api.md)) | **[run]** |
| Headers written into a new `output_directory` after resume ([API](api.md)) | **[test: `tests/other/test_evolution_output_files.py`]** |
| Example schedule: 10 steps, `save_every=4`, `diagnostics_every=3` ([Outputs](outputs_and_diagnostics.md)) | **[run]** |
| Single-particle trajectory tracking; 11 rows for 10 steps, `save_every=4` ([Outputs](outputs_and_diagnostics.md)) | **[run]**, **[test: `tests/other/test_evolution_output_files.py`]** |
| Rows and headers of `particle_trajectory.csv` and `max_locations.txt`, centre of the radial profile ([Outputs](outputs_and_diagnostics.md)) | **[test: `tests/other/test_evolution_output_files.py`]** |
| `max_values.csv` header `s=None` for spin 0 ([Outputs](outputs_and_diagnostics.md)) | **[run]** |
| A `resume` into the same folder appends a second `lifecycle` entry ([Outputs](outputs_and_diagnostics.md)) | **[run]** |
| Energy units mass × (length/time)² ([Outputs](outputs_and_diagnostics.md)) | **[unverified]**: derived from the definitions, not checked numerically |
| FFT counts per operation and configuration ([Cost](ev-cost)) | **[run, N = 16, one wave function, 3D]** |
| FFT counts of orders 4 and 6 with baryons, and with more than one wave function | **[unverified]**: derived from the code, not counted |
| Optional versus always-executed work | code reading |
| Wall time per step | **[run, 2026-11-23]** |

## Source pointers

Functions that implement the loop.

| Topic | Code |
|---|---|
| Total density, sink potential | `_compute_total_density`, `_compute_sink_potential_analytic_kspace` |
| Density maximum | `_density_max_location` |
| Loop hooks | `_perform_sink_accretion`, `_perform_sink_merging`, `_check_and_form_sinks`, `_perform_evolution_step`, `_finalize_evolution` |
| Order 2 | `_evolve_order_2`, `_kick_all_wave_functions`, `_drift_all_wave_functions`, `_baryon_environment`, `_set_gas_potential`, `_book_sponge_energy` |
| Time-centred force | `_time_centered_forces` |
| Orders 4 and 6 | `_evolve_order_4`, `_evolve_order_6`; coefficients from `_calculate_coefficients_and_propagators` |
| Particle, sink and gas integrators | `NBody.drift`, `SinkNBody.drift`, `Fluid.drift` |
| Energy diagnostics | `Diagnostics.compute_energy`, `Scribe.log_energy_detailed`, `SinkNBody.potential_energy_analytic` |
| Output files and restart headers | `Scribe.setup_directories`, `Scribe.save_snapshots`, `Scribe.save_final_state`, `Scribe.write_missing_headers` |

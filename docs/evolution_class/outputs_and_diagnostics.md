(ev-schedules)=
# Outputs and diagnostics

The tables below describe fixed-step runs. Adaptive comoving runs count accepted steps for snapshot and energy cadence and write both at the endpoint. Their periodic snapshots include `_step_<NNNNNNNN>` in the filename. Both comoving modes write `cosmology.csv`. See [Comoving evolution](../cosmology.md).

## Schedules

- `save_every`: snapshots at times `save_every*h, 2*save_every*h, …`; the initial state (`t = 0`) is always saved on a fresh run.
  A final snapshot at the requested `total_time` is written by `save_final_state` only if `num_steps % save_every != 0` (otherwise the regular save step wrote
  it). Non-comoving runs write the final checkpoint once in either case.
- `diagnostics_every`: energy records at `(step + 1) * h`, plus one record at `t = 0` on a fresh run. The final time has a record only if
  `num_steps % diagnostics_every == 0`.
- Rotation curves are written only at save steps (not for an extra final snapshot). The radial profile and the density maximum are also computed for the
  final state; if the final time is a save step, the profile file of that time is rewritten.
- `max_values.csv`: one value per step `0 … num_steps` (step 0 before the loop on a fresh run, then `step + 1` after each step): the maximum of
  `total_density` (without sinks).
- Example: 10 steps, `save_every=4`, `diagnostics_every=3` gives `accessible_times = [0, 0.004, 0.008, 0.01]` and energy records at
  `t = 0, 0.003, 0.006, 0.009`.

(ev-trajectory)=
### Single-particle trajectory

`track_particle` is set automatically when `sim.baryonic_matter` holds exactly one system and that system has an attribute `N == 1` (a one-particle `Baryons`
or a one-sink `SinkNBody`; a gas system has no such `N`); "Single particle detected: Trajectory tracking enabled." is printed. At the start of every
step the position `positions[0]` at time `step*h` is appended to a buffer, the position after the last step is appended after the loop, and the buffer is
written to `particle_trajectory.csv` at every save step and after the loop. The file has one row for every time $0, h, \ldots, t_\mathrm{total}$
(10 steps, `save_every=4` gives 11 rows).

(ev-output-files)=
## Output files

All in the run folder `sim.snapshot_directory`. Times in file names are formatted `f"{t:.6f}"` (the initial state is `..._at_time_0.npy`). Units are
simulation units (default kpc, Gyr, Msun; densities Msun/kpc³).

| File | Written | Content |
|---|---|---|
| `wf_<i>_snapshot_at_time_<t>.npy` | `t = 0`, every save step, final time (if not a save step) | $\psi_i$, `complex128`, `(N,)*dim` |
| `total_density_snapshot_at_time_<t>.npy` | same times | $\sum_i \lvert\psi_i\rvert^2$ + particles + gas + **sinks** (deposited), `float64` |
| `baryons_snapshot_at_time_<t>.npy` | every save step and the final time, only with baryons; **not** at `t = 0` | summed deposited density of all baryonic systems, including gas and sinks |
| `energy.csv` | header at start; one line per energy record | [columns below](ev-energy-csv) |
| `energy.txt` | once, at the end | the same records from the in-memory log (pandas CSV, `%.15e`): `time,K_total,W,E_total,K_flow,U_quantum,K_baryons,W_self,W_static`, then `W/\|E\|` (the `W_over_E` value from `energy.csv`), then `E_diss,E_tot_cons`; **no `U_iso`** |
| `max_values.csv` | only `save_max_vals=True`: rewritten at every energy record and at the end | first two lines `,N<N>` and `,s=<spin>` (`s=None` for spin 0), then `step,max_density`; step 0 is the initial state |
| `max_locations.txt` | one row for each time $0, h, \ldots, t_\mathrm{total}$ (`num_steps + 1` rows), any `dim`; buffered, written at save steps and after the loop | header `# time, ix, iy, iz, x, y, z` in 3D (`# time, ix, iy, x, y` in 2D, `# time, ix, x` in 1D); position of the maximum of `total_density` (without sinks), indices and coordinates in `%.9e` |
| `density_profiles/density_data_at_time_<t>.csv` | `t = 0`, every save step, final state (any `dim`) | header `radius,density`; spherical (3D), circular (2D) or $\lvert x\rvert$ (1D) average of `total_density` (without sinks) around the maximum cell of the same density, periodic minimum-image distances, 250 geometric bins from 0.003 to $0.95 L/2$ plus the bin from 0; only bins with cells are written |
| `rotational_velocity.dat` | every save step, for every non-sink baryonic component | header `time,component,R,vphi_mean,vphi_std,weight`; 40 radial bins per component, `%.15e`, empty bins have `nan` and weight 0; see [Rotation curves](../rotation_curves.md) |
| `rotation_frames.csv` | every save step, per component | header `time,component,center_x,center_y,center_z,bulk_vx,bulk_vy,bulk_vz,axis_x,axis_y,axis_z,rmax,zmax,mass_fraction,enclosed_mass_fraction,axis_coherence,status,length_unit,velocity_unit,mass_unit,time_unit` |
| `particle_trajectory.csv` | header at start; flushed at save steps and after the loop | `time,x,y,z` of the tracked particle; header only otherwise |
| `metadata.txt` | once, at the end | `Total steps`, `Time step`, `Total time`, `Method order`, `Number of wave functions`, `Accessible times:` and the comma-separated list |
| `run_config.json` | at the start (`status: "running"`), at the end (`"completed"`) | [below](ev-run-config) |
| `checkpoints/step_<NNNNNNNN>/`, `checkpoints/latest.json` | every save step and the final step in non-comoving runs | [Checkpoints](sim-checkpoints); a checkpoint refers to the ψ snapshot of the same step instead of copying it |
| `static_potential.npy` | first checkpoint, only with `static_potential` | the evaluated field |

```{note}
There is no separate gas snapshot file; the gas density is part of `baryons_snapshot_…` and `total_density_snapshot_…`.
After a restart, the text files may contain duplicate rows: see [Restart behaviour](ev-restart).
```

(ev-energy-csv)=
### `energy.csv` columns

`time,K_total,W,U_iso,E_total,K_flow,U_quantum,K_baryons,W_self,W_static,W_over_E,E_diss,E_tot_cons`, all `%.15e`; `time = (step + 1) * h` (`0` for the
initial record). `W_over_E = W / |E_total|` (`nan` if `E_total == 0`). Definitions: [Energy diagnostics](ev-energy-diagnostics).

(ev-run-config)=
### `run_config.json`

Keys: `schema_version` (1), `simulation` (constructor arguments, class-level switches, `static_potential` as a dotted name or null), `random_seeds`
(`wave_vectors`), `git` (`commit`, `dirty`; taken at the start and at the end; null if git fails), `components` (type, name, count of every baryonic
system), `wave_functions` (packet type, means, momenta, deviations, omega, multiplicity, desired mass), `lifecycle`.

`lifecycle` is a list with one entry per `run_id` (one per `Simulation_Class` object): `run_id`, `started_at`, `mode` (`new`, `resume`, …), `status`
(`running` while the loop runs, `completed` at the end; it stays `running` if the run was killed), `source_checkpoint`, `source_step`, `source_time`,
`parameter_changes`, `schedule` (`start_step`, `save_every`, `diagnostics_every`), `current_step`, `current_time`, `completed_at`. The file is replaced
atomically. A `resume` into the same folder appends a second entry.

(ev-energy-diagnostics)=
## Energy diagnostics

At interior order-2 records, the loop temporarily applies the closing half kick to synchronize the wave phase, then restores the stored wave state. Sponge runs use the stored state for the record. Fixed-step comoving runs with particles and adaptive comoving runs already synchronize each step. See [Order 2](ev-order2).

| Column | Definition |
|---|---|
| `K_flow`, `U_quantum` | per ψ component: $K_\psi = \tfrac12\tilde\hbar^2\int\lvert\nabla\psi\rvert^2dV$, split into the quantum-pressure part $U_q = \tfrac12\tilde\hbar^2\int\lvert\nabla\sqrt\rho\rvert^2dV$ and $K_\mathrm{flow} = K_\psi - U_q$; summed over components (gradients by FFT) |
| `K_baryons` | $\sum$ `kinetic_energy()` of every baryonic system that has it: particles $\tfrac12 m v^2$, sinks, gas $\tfrac12\int\rho v^2dV$ |
| `K_total` | `K_flow + U_quantum + K_baryons` |
| `W_self` | **Gravitational** (self-gravity) energy, not an energy of the ψ self-interaction (that is added to `W` only, see below): $\tfrac12\int\rho_w\phi_w\,dV + W_{ss} + \tfrac12\int(\rho_w\phi_s + \rho_s\phi_w)dV$. $\rho_w$ = `total_density` (ψ + particles + gas, not sinks; the particles enter with their Gaussian-shaped density in periodic runs, [Gravity of the particles](nb-gravity), so $W$ is the energy of the force that acts on them), $\phi_w$ its Poisson potential (0 if `use_gravity=False`); $\rho_s$, $\phi_s$ = deposited density and analytic potential of all sinks; $W_{ss}$ = sink–sink term (grid integral $\tfrac12\int\rho_s\phi_s dV$, or the analytic pair sum `SinkNBody.potential_energy_analytic` when a sink has `smooth_force`, the default; $\rho_s$ is then the Gaussian-smoothed deposit) |
| `W_static` | $\int(\rho_w+\rho_s)\,\mathrm{Re}\,\phi_\mathrm{static}\,dV$ (no factor ½); 0 without `static_potential`; the field evaluated once by `Evolution` is reused at every record (the callable is called again only if `sim.static_potential` was replaced) |
| `W` | `W_self + W_static` (+ $U_\mathrm{self}$ if `self_int_model != 0`, [Self-interaction](../self_interaction.md)) |
| `U_iso` | $\sum$ `gas.internal_energy()` over gas systems: $\int\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})dV$; 0 without gas |
| `E_total` | `K_total + W + U_iso` (computed in `Scribe.log_energy_detailed`) |
| `E_diss` | cumulative energy removed from the logged quantities: `sim.E_diss_sponge_total` (booked at every kick by `_book_sponge_energy`) + for every sink system `E_diss_kin_total` + `E_diss_formation_total` + `E_diss_merge_total` + `E_diss_uldm_total` |
| `E_tot_cons` | `E_total + E_diss`: conserved up to the integrator error when everything that dissipates is booked |

```{warning}
Not in any column: `Fluid.E_guard_injected` (energy added by the internal-energy floor guard).
```

Energy has units mass × (length/time)² in simulation units (Msun kpc²/Gyr² by default); derived from the definitions, not checked numerically.

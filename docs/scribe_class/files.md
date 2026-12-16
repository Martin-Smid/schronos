# Scribe output files

(scr-lifecycle)=
## When files are written

| Files | Write timing |
|---|---|
| `energy.csv` | One row per energy record. Includes `U_iso` and the ratio column `W_over_E`. |
| `energy.txt` | Rewritten at finalization from the in-memory energy log. |
| `extra_diagnostics.csv` | One row per energy record when `sim.evolution.log_extra_diagnostics` is enabled. |
| `max_locations.txt`, `particle_trajectory.csv` | Buffered and appended at save steps and finalization in the fixed-step loop. The trajectory has rows when the single-particle tracker is active. An interruption can lose rows still in memory. |
| `rotational_velocity.dat`, `rotation_frames.csv` | Append curve bins and their measurement frames when rotation diagnostics supply them. |
| `max_values.csv` | With `save_max_vals`, flushed with energy records and rewritten at finalization. The first two lines are `,N<N>` and `,s=<spin>`, followed by `step,value` rows. |
| `metadata.txt` | At finalization. Records the step count, time step, total time, evolution order, number of wave functions, and comma-separated accessible snapshot times. |

`energy.txt` is CSV and names the ratio column `W/|E|`. Use `energy.csv` to read `U_iso` separately from the total.

`max_locations.txt` rows contain the time, the grid indices for the maximum-density cell, and the coordinates of that cell. The file has one index and one coordinate per dimension.

(scr-formats)=
## Snapshot formats

Fixed-step wave snapshots use `wf_<i>_snapshot_at_time_<t>.npy` and contain the complex wave amplitudes. The optional `total_density_snapshot_at_time_<t>.npy` and `baryons_snapshot_at_time_<t>.npy` contain density grids. A fresh run uses `0` for the initial time tag. Later tags use six decimal places, so fixed-step saves with the same rounded time can overwrite one another. Fixed-step radial profiles use `density_profiles/density_data_at_time_<t>.csv`, with columns `radius,density`.

### Adaptive cosmology

A fresh run uses the usual time-zero filenames. Subsequent snapshots include an eight-digit step number, for example `wf_0_snapshot_step_00000012_at_time_0.123456.npy`. The suffix also applies to the density snapshots. New output from a resume begins with a step-tagged snapshot of the checkpoint state.

Snapshot times and energy times are elapsed supercomoving time, $\tau-\tau_i$. Use `cosmology.csv` to match a step to its absolute supercomoving time `tau`, scale factor `a`, cosmic time `t`, and accepted step size `h`. The starting row has empty `h` and `limiter` fields. The loop writes snapshots and checkpoints on the save cadence and at the endpoint, and records energy on the diagnostics cadence as well as at the segment's start and end. Metadata reports `Time step: adaptive`. The adaptive loop skips radial profiles, maximum-location rows, particle trajectories, and rotation curves.

(scr-run-config)=
## Run configuration

`run_config.json` records simulation parameters, inputs, and a `lifecycle` entry for each run or resume that writes to the folder. The entry records the output schedule, checkpoint source, current step and time, and status. Scribe replaces the file atomically at the start and end of evolution. An interrupted run can still show `running`. If an existing config is unreadable, Scribe preserves it as `run_config.json.corrupt-<uuid>` and starts a fresh lifecycle. See [run modes and restarts](../run_modes.md) for how the output directory is chosen.

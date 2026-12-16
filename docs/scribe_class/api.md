# Scribe API

(scr-attributes)=
## State

| Attribute | Contents |
|---|---|
| `snapshot_directory` | Run directory. The individual output paths are set during directory setup or restart. |
| `accessible_times`, `wave_values` | Saved times and one list of snapshot paths per wave function, in the same order. |
| `energy_log` | In-memory energy records behind `energy.txt`. The total includes `U_iso`, which has its own column in `energy.csv`. |
| `max_wave_vals_during_evolution` | Mapping of step number to maximum density when `save_max_vals` is enabled. |
| `write_errors` | Count of handled energy, density snapshot, or rotation-curve write failures in this run. Evolution reports these at finalization. |

(scr-methods)=
## Methods

Most methods are called by Evolution. The table uses abbreviated signatures where only the method name is needed. See [file formats and timing](files.md) for what each run mode writes.

| Method | Behavior |
|---|---|
| `setup_directories(num_wave_functions)` | Creates the run directory and initial CSV and text headers. Initializes the snapshot index at time zero. Returns the directory path. |
| `write_missing_headers()` | Creates missing energy, trajectory, maximum-location, and rotation-curve files at the configured paths. |
| `save_initial_states(wave_functions, total_density=None)` | Writes the fresh run's wave functions and optional total density at time zero. |
| `save_snapshots(wave_functions, current_time, total_density=None, baryon_density=None, *, step=None)` | Saves arrays, records the time and wave paths, and returns the wave filenames. Supplying `step` adds a step number to each filename. |
| `latest_wave_snapshot_files()` | Returns the latest path per wave function, or `None` for components without a snapshot. Checkpoints can reference these files. |
| `save_final_state(wave_functions, num_steps, save_every, h=None, total_time=None, total_density=None)` | Requires `total_time`. At an off-schedule endpoint it saves the wave arrays, supplied total density, and deposited baryon density if present. Returns wave filenames. `h` is accepted for older callers. |
| `get_wave_function_at_time(time, wf_index=None, num_wave_functions=None)` | Loads the closest recorded snapshot as a CuPy array without interpolation. Omitting `wf_index` returns the sum of the wave amplitudes. Use `wf_index` to select a single component. |
| `log_energy_detailed(...)`, `save_energy_log()` | Append a record to `energy.csv` and memory, then export the in-memory records to `energy.txt` at finalization. |
| `log_extra_diagnostics(time_value, values)` | Appends time and the supplied diagnostics to `extra_diagnostics.csv`, with column names from the first record. |
| `record_max_location(*indices_and_time)`, `flush_max_locations()` | Buffer and append maximum-density locations. Pass one grid index per dimension followed by the time. |
| `log_single_particle(time, position)`, `flush_trajectory_buffer()` | Buffer and append the tracked particle's three position coordinates. |
| `track_max_value(step, max_value)`, `flush_max_values(resolution, spin)`, `save_max_values(resolution, spin)` | Record maxima in memory, flush recorded values at diagnostics intervals, and rewrite the complete series at finalization. |
| `save_radial_density_profile(bin_centers, rho_avg, current_time)` | Writes a radial density profile CSV at the specified time. |
| `save_rotation_curve(..., frame=None)` | Appends one row per finite radial bin and writes a frame row when frame data are supplied. |
| `save_metadata(...)`, `save_run_config(status, current_step)` | Write the snapshot index and run metadata. See [run configuration](scr-run-config) for lifecycle entries. |

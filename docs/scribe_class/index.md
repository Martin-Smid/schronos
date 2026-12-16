(scr-class)=
# Scribe

`Evolution_Class` creates a {py:class}`Scribe <schronos.Classes.Scribe_Class.Scribe>` when the simulation is initialized. Scribe writes wave and density snapshots, diagnostics, metadata, and run configuration. Evolution sets the output schedule and writes checkpoints through the checkpointing module.

(scr-creation)=
## Find the output

Set `output_root` when constructing the simulation. Scribe copies it during initialization and creates a timestamped run directory for a fresh run. After `sim.evolve()`, `sim.snapshot_directory` points to the run directory, and `sim.accessible_times` and `sim.wave_values` contain the times and corresponding wave snapshot paths.

(scr-interface)=
## Diagnostics

[Diagnostics](../diagnostics_class/index.md) computes the energy terms, radial profiles, and rotation curves that Evolution passes to Scribe. Scribe calculates `E_total = K_total + W + U_iso`, `W_over_E = W / abs(E_total)` (NaN for zero energy), and `E_tot_cons = E_total + E_diss`. See [output schedules and energy columns](../evolution_class/outputs_and_diagnostics.md).

(scr-restart)=
## Restarts

Resuming a physical run in place appends to existing diagnostic files. If you select an earlier checkpoint, rows already on disk after that checkpoint can appear twice. An adaptive cosmology restart writes a new output directory beginning at the loaded checkpoint. See [Run modes and restarts](../run_modes.md) for directory and checkpoint selection.

```{toctree}
:hidden:

api
files
performance_and_validation
```

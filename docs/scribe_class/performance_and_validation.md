# Plotting and validation

(scr-example)=
## Plot saved wave density

Use `plot_wave_function_panel` from the module named `system_fucntions` to plot $|\psi|^2$ for a saved wave component. It accepts a 2D array or a slice through a 3D array. By default, a 3D plot uses the middle slice and both axes use grid indices.

```python
from pathlib import Path

from schronos.Functions.system_fucntions import plot_wave_function_panel

run = Path("schronos_output/simulation_...")  # replace with your run directory
metadata = (run / "metadata.txt").read_text()
times = [float(t) for t in metadata.split("Accessible times:\n", 1)[1].split(",")]
plot_wave_function_panel(
    run,
    wf_number=0,  # selects wf_0
    times=times[:4],
    ncols=2,
    save_path=run / "wf0_density.pdf",
)
```

`plot_wave_function_snapshots` in the same module writes one JPEG per snapshot to `plots_wf_<i>/` by default. Both helpers find adaptive step-tagged files. They identify times by the rounded filename tag, so snapshots sharing a tag can be ambiguous and per-snapshot JPEGs can overwrite one another. For those cases, select the exact step-tagged file and load it with `numpy.load`. `plot_multiple_wave_functions` constructs fixed-step filenames and misses adaptive files with step tags.

(scr-tests)=
## Regression coverage

| Test in `tests/other/` | Coverage |
|---|---|
| `test_evolution_output_files.py` | Trajectory and maximum-location rows, headers on a restart into a new directory, and radial-profile centering. |
| `test_max_values_during_run.py` | Incremental maximum-density output and compatibility with the reader. |
| `test_output_root.py`, `test_checkpoint_snapshot_reuse.py` | Output directory selection, snapshot reuse by checkpoints, and equality of final wave arrays after resume. |
| `test_scribe_diagnostics_fixes.py` | Run-config replacement retries, preservation of a corrupt config, final-save calling conventions, and write-error accounting. |
| `test_cosmology_adaptive.py` | Adaptive clock output and checkpoint continuation. |

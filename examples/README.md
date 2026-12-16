# Examples

Run these files from the repository root. Replace `simulation_...` placeholders
with one of your output directories under `schronos_output`.

- `initialize_simulation.py` creates and evolves a small ULDM simulation.
- `resume_aborted_simulation.py` resumes from the latest saved checkpoint.
- `start_new_segment.py` branches a completed endpoint into a new run.
- `add_sink_after_relaxation.py` adds a central sink to a relaxed system.

`resume()` starts evolution itself. After `start_new_segment()`, call `evolve()`.

Runs containing `Fluid` require `order_of_evolution=2`. Orders 4 and 6
contain negative substeps, which cause these runs to raise an error before
evolution begins. Gas steps must be finite and non-negative.

## Run a soliton, load its checkpoint, and plot the results

After [installation](../README.md#installation), run from the repository root.

```bash
python -m examples.initialize_simulation
```

You can also run the file directly with `python examples/initialize_simulation.py`.

The command prints the output directory. To plot a saved wave snapshot, use
the printed path in the [wave-density example](../docs/scribe_class/performance_and_validation.md#plot-saved-wave-density).
The soliton run contains only the wave field. To generate rotation-curve data,
load its final checkpoint and evolve a short segment with a ring of particles.
Run this in Python, using the printed output path.

```python
from examples._runtime import configure_cuda_on_windows

configure_cuda_on_windows()

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Simulation_Class import Simulation_Class

sim = Simulation_Class.from_checkpoint("schronos_output/simulation_...")
sim.start_new_segment(total_time=0.01)
sim.add_baryons(Baryons(sim, 64, 1e5, init_profile="ring", radius=2.0, velocity=10.0))
sim.evolve(save_every=5)
print(sim.snapshot_directory)
```

Use the printed path of the new segment with `plots.plot_rot_curves`.
See [Rotation curves](../docs/rotation_curves.md) for the diagnostic conventions.

## Plot simulation outputs

Run these commands from the repository root. Pass a run directory explicitly or
use its `simulation_*` basename. With no argument, each command looks for the
latest matching `simulation_*` run in `data/`, then in `schronos_output/`.
Plots save into the run directory by default, or the first run directory for
comparisons. All commands accept `--output figure.png` and `--no-show`.

```bash
python -m plots.plot_from_snapshot simulation_... --component all --time 0.01 --z-index 16
python -m plots.plot_density simulation_... --time 0.01
python -m plots.plot_energies simulation_...
python -m plots.plot_max_values simulation_... --no-show
python -m plots.trajectory_plotting simulation_... --plane xy
python -m plots.plot_particle_trajectory simulation_... --plane xy
python -m plots.plot_rot_curves simulation_... --time 0.01
```

- `plot_from_snapshot` selects total density (`all`), baryon density (`baryons`), or wave density (`uldm`). The default component is `all`. `--z-index` selects the XY slice in 3D and defaults to the middle slice.
- For a physical 3D snapshot, install `python -m pip install -e ".[plots]"` and use `python -m plots.plot_from_snapshot --projection --log --cmap cmyt.algae` for a surface density map. The projection integrates along z and loads the full cube. Omit `--projection` to read just one plane.
- `plot_density` shows saved radial profiles from fixed-step runs on log axes. For snapshots, profiles, and rotation curves, `--time` chooses the nearest saved time. The default is the latest time available to the plotter.
- `plot_energies` shows the recorded energy history. `plot_max_values` uses `max_values.csv` from runs with `save_max_vals=True` and plots `(peak density / initial recorded peak density) ** 0.25`. The CLI also runs as `python plots/plot_max_values.py`.
- `trajectory_plotting` follows the density maximum recorded in `max_locations.txt`. `plot_particle_trajectory` follows a tracked particle from `particle_trajectory.csv`.
- `plot_rot_curves` shows the mean azimuthal velocity and its dispersion. Use `--gas`, `--nbody`, or `--component NAME` to filter components.

# User guide

A simulation starts with a domain and time grid. Add the matter components, then call `evolve()`. The default units are kpc, solar masses and Gyr, with the wave particle mass `m_s` in eV/c². See [Installation](installation.md) for the CUDA and CuPy setup.

## Run a small soliton

From the repository root, run `python -m examples.initialize_simulation`, or use this setup after configuring CUDA.

```python
from importlib.resources import files
from schronos import Simulation_Class, Wave_vector_class

profile = files("schronos").joinpath("solitons", "GroundState(1).dat")

sim = Simulation_Class(
    dim=3, boundaries=[(-10, 10)] * 3, N=32,
    total_time=0.01, h=0.001, save_max_vals=True,
)
sim.add_wave_vector(Wave_vector_class(
    simulation=sim,
    packet_type=str(profile),
    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
    mass=1, omega=1, spin=0, desired_soliton_mass=53_090_064.0, random_seed=42,
))
sim.evolve(save_every=5)
print(sim.snapshot_directory)
```

The example uses a small grid to show how to configure a run and inspect its output. See [Simulation configuration](simulation_class/configuration.md) for the constructor and numerical limits.

## Attach matter

| Component | How to add it |
|---|---|
| [Wave fields](wave_vector_class/index.md) | Call `sim.add_wave_vector(wave_vector)`. Use a built-in packet type such as `"gaussian"`, `"LHO"` or `"blank"`, or supply a profile file. |
| [Collisionless particles](nbody_particles_class/index.md) | Construct `Baryons` with `simulation=sim` and call `sim.add_baryons(particles)`. |
| [Gas](fluid_class/index.md) | Construct `Fluid` on the simulation grid and call `sim.add_baryons(gas)`. Use order 2. |
| [Sinks](sink_nbody_class/index.md) | Construct one `SinkNBody` system and call `sim.add_baryons(sinks)`. Place multiple sinks in that system. |

Add matter before initialization. Use the [physics settings](simulation_class/physics.md) to add a static potential, self-interaction, a wave sponge or automatic sink formation. Sinks can also be added to a completed run before [evolving a new segment](sim-recipes).

## Choose the grid and time step

Use a duration that is an integer multiple of `h` for fixed-step runs. Initialization checks the wave step against the grid spacing and initial potential. If it raises a time-step error, reduce `h`. Gas also takes automatic CFL substeps. The gas module's `free_fall_estimate` gives a collapse time estimate for planning the run. See [Time-step restriction](sim-time-step) and [Run modes](run_modes.md) for mode-specific rules.

Grid storage grows as `N**dim`. The wave data are complex128 in current simulations. If GPU memory runs out, lower `N` or reduce the number of wave components.

## Inspect the outputs

Set `output_root="my_runs"` in the constructor to choose the parent of the `simulation_<timestamp>` folders. The default parent is `schronos_output`.

`save_every` controls the snapshot cadence. `diagnostics_every` controls the energy logging cadence independently. Saving snapshots every step can use substantial disk space. See [Output files](scribe_class/files.md) for the file names and contents.

From the repository root, run the plotters against a run directory. `--no-show` saves the figure without opening a window. The examples guide covers run selection and the commands for density, energy, trajectories, and rotation curves. [Plot simulation outputs](https://github.com/Martin-Smid/schronos/blob/main/examples/README.md#plot-simulation-outputs)

```bash
python -m plots.plot_from_snapshot schronos_output/simulation_... --component all --no-show
python -m plots.plot_max_values schronos_output/simulation_... --no-show
```

### Project a 3D density field

From the repository root, install the optional `yt` dependency and integrate the latest wave density along the z axis:

```bash
python -m pip install -e ".[plots]"
python -m plots.plot_from_snapshot --component uldm --projection --log --cmap cmyt.algae --no-show
```

A slice shows volume density ($M_\odot/\mathrm{kpc}^3$ in the default units). A projection shows surface density ($M_\odot/\mathrm{kpc}^2$) and reads the full cube into memory. For adaptive cosmological runs the coordinates and densities are comoving. The snapshot time is in the simulation's time units.

With `yt` installed, physical 3D snapshots use it for both views. Without it, slices still work. The projection requires box boundaries and physical units in `run_config.json`. Use `--output` to choose a file or keep the separate `density_` and `projection_` filenames.

## Recover or continue a run

Use `from_checkpoint` and `resume` after an interruption. At a completed physical endpoint, use `start_new_segment` and then call `evolve`. The [run modes guide](run_modes.md) covers checkpoint paths, output directories, adaptive comoving recovery and older files.

## Find a validation case

The [tests catalog](tests_catalog.md) lists gas, particle, wave, sink and integration cases. The [validation notes](simulation_class/validation.md) identify the checks related to the simulation API.

# Run modes and restarts

| Mode | Components and time stepping | Restart support |
|---|---|---|
| Physical box | Waves, collisionless particles, gas and sinks. Use order 2 with baryonic components. Orders 4 and 6 are wave splitting schemes for supported real potentials. | Resume an interrupted run or start a segment from a completed endpoint. |
| Comoving box (experimental) | Periodic order 2 with waves, collisionless particles or both. Fixed or adaptive steps. | Adaptive runs can resume to the original endpoint. |

(sim-restart)=
## Recover an interrupted physical run

Keep the entire run directory. Checkpoints can refer to wave snapshots and other shared files outside their own step folder. A density snapshot contains neither the wave phase nor the integrator state.

```python
from pathlib import Path
from schronos import Simulation_Class

run = Path("schronos_output") / "simulation_..."  # replace with your run folder
sim = Simulation_Class.from_checkpoint(run)
sim.resume()
```

(sim-from-checkpoint)=
### Select a checkpoint

`Simulation_Class.from_checkpoint(path, static_potential=None, output_directory=None, accept_legacy_uldm_model=False)` accepts a run directory, its `checkpoints/` directory, a `step_*` directory or the path to `manifest.json` or `latest.json`. A run or checkpoints directory selects the latest published checkpoint. Use a step directory such as `checkpoints/step_00000003/` to select an earlier save.

The loader restores the evaluated static potential when present. An explicit `static_potential` callable takes precedence and is required for older checkpoints that record the flag alone. Changing the field changes the physics.

(sim-resume)=
### Resume the saved integration

`resume(until=None, save_every=None, diagnostics_every=None)` advances the simulation and returns the list of final wave functions. A physical checkpoint at an interior step may contain a pending half kick. The evolution loop handles that stage automatically.

Physical runs recover to the configured duration by default. To choose another endpoint, pass `until=T` as an absolute time on the existing time grid. It must be an integer multiple of `h`, within the integrator's numerical tolerance, and later than the checkpoint time. If the original duration was rounded down to a whole step, pass the desired grid-aligned time explicitly. The saved output cadences apply unless overridden.

Physical runs resume into the original folder by default. Replaying a saved interval there can overwrite snapshots at matching times, append duplicate diagnostic rows and update `checkpoints/latest.json`. To preserve the source outputs, pass `output_directory=` to `from_checkpoint`. Earlier snapshots are not copied.

(sim-start-new-segment)=
## Continue a completed physical run

At a completed endpoint the wave integrator has applied its closing kick. Load the final checkpoint or use the simulation object immediately after a completed `evolve()`, then start a segment.

```python
sim = Simulation_Class.from_checkpoint(run)
sim.start_new_segment(total_time=0.5, h=0.001)
sim.evolve(save_every=50)
```

`start_new_segment(total_time, **changes)` modifies and returns the simulation. The example adds 0.5 Gyr in default units. The new duration must be a positive integer multiple of the segment's `h`. The time and step counters start at zero and the next `evolve()` writes a new run directory under `output_root`.

Supported keyword changes are `h`, `order_of_evolution`, `use_gravity`, `static_potential`, `use_sponge`, `sponge_V0`, `save_max_vals`, `self_int_model`, `self_int_g`, `self_int_lambda`, `self_int_g5` and `sink_formation`. This interface retains the grid, box and units. Attach new components before evolving, for example [a sink after relaxation](sim-recipes). The closing and opening wave half kicks can compose up to roundoff with unchanged settings. Starting a fresh segment is a separate integration interval.

(sim-checkpoints)=
## Checkpoint files

Physical and adaptive comoving runs write a checkpoint at scheduled saves and at the final step. `<run>/checkpoints/latest.json` points to the newest `step_*/manifest.json`. The manifest records configuration, integration and output state, and references the arrays. When a matching wave snapshot exists, the checkpoint can reuse it. Otherwise it stores the wave array in the step folder. The evaluated static potential is stored once per physical run as `static_potential.npy` when configured. External density, when supplied, is stored in the checkpoint.

Component state includes the gas variables and integration settings, particle phase-space arrays and the supported sink state and settings. Current sink settings restore on individual sink systems. The saved defaults for subsequently formed sinks belong to the simulation. The loader maps old sink class settings into this arrangement.

(restart-guarantees)=
### What a restart guarantees

Three statements, tested separately:

1. **Serialization is exact.** Everything stored in a checkpoint (wave functions, particle and sink arrays, sink accumulators and counters, sink tracker, step, time) is read back bitwise: the state right after loading equals the state at the moment of saving (`tests/other/test_restart_particles.py`, ten of ten runs in the measurement).
2. **Continuation of deterministic configurations is bitwise.** Without N-body particles (waves, sinks with the ULDM absorption, gas) a resumed run equals the uninterrupted run bit for bit (`tests/other/test_restart_bitwise.py`; ten uninterrupted runs and ten restarts were bitwise identical in the measurement, 45 of 45 pairs for every quantity).
3. **Continuation with N-body particles is reproducible to rounding, not bitwise.** The CIC deposit of the particles uses `atomicAdd`, whose summation order is decided by the GPU, so two uninterrupted runs of the same input already differ at rounding level. In the measurement (ten uninterrupted runs, ten restarts from the same checkpoint, 20 steps with $\psi$, 50 particles and a sink): $\psi$ differs by $6\times10^{-16}$ and the velocities by $2\times10^{-16}$ of their maxima, the sink angular momentum by $3\times10^{-15}$; the scatter between restarts and between uninterrupted runs is the same, so the restart adds no error. The test accepts $3\times10^{-14}$ of the scale of each quantity (the pending sink mass is measured against the sink mass, the pending momentum against the sink velocity: they are residues of a cancellation, $4\times10^{-11}$ absolute for a $10^9$ mass, below the rounding of the mass itself). Over many steps the scatter can grow (exponentially after a violent event such as an accretion burst, see [Performance notes](performance_notes.md)); a longer run is not claimed to reproduce bitwise, only statistically.

Bitwise continuation across devices, CuPy versions or software versions is not claimed in any case.

## Gas in a physical box

Use order 2. Gas can take several CFL substeps during one simulation step. Its defaults are MUSCL reconstruction, the van Leer limiter, HLLC fluxes, SSP-RK2 and alternating sweep directions. See [gas numerics](gas-numerics) for the gravity coupling and alternative schemes.

Gas checkpoints store the hydro settings and the count that controls axis ordering after restart. A legacy gas checkpoint missing this state emits a warning. Bitwise continuation across devices or software versions is outside the restart checks.

## Comoving runs

Comoving runs use a periodic order-2 box in physical units with time in Gyr. They support waves and collisionless particles. Gas, sinks and sink formation, the sponge, static potentials, external density and self-interactions are unsupported. See [Cosmology](cosmology.md) for setup, fixed and adaptive stepping, and the time coordinate.

Fixed-step comoving runs do not write restart checkpoints. Adaptive checkpoints store synchronized waves and momenta at accepted step boundaries. Load a checkpoint before the endpoint and call `resume()` to continue to the original `a_f`. The resumed run writes a new output directory by default. An explicit `output_directory` must be empty. The new `cosmology.csv` begins at the checkpoint step. Keep the original file for the earlier history. Neither comoving mode supports `start_new_segment()`.

## Older checkpoints and scripts

`schronos.Functions.restart_sim.restart_simulation(checkpoint_path, static_potential=None, output_directory=None)` loads a checkpoint and returns `(simulation, current_step, manifest)` for older scripts. Call `simulation.resume()` to advance it. New scripts can call `Simulation_Class.from_checkpoint` directly.

Older checkpoints using the removed self-interaction term cannot be resumed. A checkpoint that predates sink model version 2 and enabled ULDM absorption is rejected by default. Passing `accept_legacy_uldm_model=True` opts into the current absorption model, which uses the black-hole mass for the rate and credits absorbed mass to the black hole. Use the original solver version to continue with the old model.

## Generate a soliton profile

The radial solver uses NumPy and SciPy. Masses are in solar masses, lengths
in kpc and the particle mass in eV. Run in a writable directory.

```python
from schronos.DressedSoliton import solve_physical, write_profile

solution = solve_physical(m_ev=2.5e-22, m_bh=0.0, m_sol=5.309e7)
write_profile("soliton.dat", solution)
```

Use the file path as `packet_type` and the returned `solution["mass"]` as
`desired_soliton_mass`. With a central black hole, solve again at the
desired mass instead of rescaling the existing profile. For a periodic
three-dimensional state use `schronos.DressedSoliton3D.make_sim` and
`relax` on the GPU. Its `save` and `load_into` functions transfer the profile,
not a complete simulation checkpoint.

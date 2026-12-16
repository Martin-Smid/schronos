# Restart examples

See [Run modes and restarts](sim-restart) for checkpoint paths, recovery, completed continuation and compatibility rules. The repository examples include `examples/resume_aborted_simulation.py` and `examples/start_new_segment.py`.

(sim-recipes)=
## Relax a soliton, then add a sink

Start with the wave-only example in the [user guide](../user_guide.md). After it finishes, use the same simulation object in the following example. You can also load its final checkpoint with `Simulation_Class.from_checkpoint(run_path)`.

```python
from schronos import SinkNBody

sim.start_new_segment(total_time=0.01)
sim.add_baryons(SinkNBody(
    simulation=sim,
    N_sinks=1,
    initial_masses=[1.0e7],  # Msun
    initial_positions=[[0.0, 0.0, 0.0]],  # kpc
    initial_velocities=[[0.0, 0.0, 0.0]],
))
sim.evolve(save_every=5)
print(sim.snapshot_directory)
```

See also `examples/add_sink_after_relaxation.py`.

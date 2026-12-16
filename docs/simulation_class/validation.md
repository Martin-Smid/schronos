(sim-validation)=
# Simulation validation

These repository tests cover the configuration, integration and restart paths.

| Feature | Repository evidence |
|---|---|
| Constructor types, units, boundary validation and fixed-step endpoint | `tests/other/test_sim_class_inputs.py`, `tests/other/test_sim_class_validation.py` |
| Initial wave time-step restriction | `tests/other/test_time_step_gravity.py`, `tests/other/test_time_step_strict.py` |
| Static potential for baryons | `tests/other/test_static_potential_baryons.py` |
| Checkpoint switches, fields and reuse of wave snapshots | `tests/other/test_checkpoint_switches.py`, `tests/other/test_checkpoint_extras.py`, `tests/other/test_checkpoint_snapshot_reuse.py` |
| Output roots, recovery and endpoint segments | `tests/other/test_output_root.py`, `tests/other/test_restart_bitwise.py` |
| Adaptive comoving recovery | `tests/other/test_cosmology_adaptive.py` |
| Gas settings, sweep count and resumed state | `tests/gas/test_gas_checkpoint_restart.py` |
| Sink settings, counters and pending reservoir mass | `tests/other/test_checkpoint_sink_state.py` |
| Sink formation configuration keys | `tests/other/test_sink_config_validation.py` |
| Sponge energy bookkeeping | `tests/other/test_sponge_energy.py` |
| Time-centred particle forces | `tests/particle/test_particle_time_centered_force.py` |
| Self-interaction off by default | `tests/other/test_self_int_default.py` |

The [tests catalog](../tests_catalog.md) links to physics and convergence cases. Restart checks use the configurations defined in the test files.

# Supported dimensions (1D, 2D, 3D)

`Simulation_Class(dim=1|2|3, ...)`. The wave-function solver and most of the machinery are written for any `dim`; the physics validation of the baryonic parts is 3D.
"Supported" means the code runs and a test covers it; "validated" means it was compared with an exact or reference solution.

| Component | 1D | 2D | 3D | Evidence (tests are in `tests/`) |
|---|---|---|---|---|
| Schrödinger solver (kinetic, `static_potential`, sponge) | yes | yes | yes | validated: exact harmonic oscillator in 1D, 2D, 3D (`ULDM/test_lho_analytic.py`), optics (`ULDM/optics/`, 1D and 2D) |
| Poisson solver (gravity of the wave function) | yes | yes | yes | validated in 3D against analytic potentials (`ULDM/test_poisson_vs_analytic.py`); 1D and 2D against a cosine density (`other/test_diagnostics_dim_agnostic.py`) |
| Self-interaction (`self_int_model`) | yes | yes | yes | Kerr validated in 1D and 2D (`ULDM/optics/test_optics_kerr_*.py`); see [Self-interaction](self_interaction.md) |
| Evolution loop, output files, `Diagnostics`, `max_locations.txt`, radial profile | yes | yes | yes | `other/test_diagnostics_dim_agnostic.py`, `other/test_evolution_output_files.py` |
| Gas (`Fluid`), hydrodynamics without gravity | yes | yes | yes | Sod, Sedov (2D, 3D), Kelvin-Helmholtz (2D), advection (1D-3D), see [Gas hydrodynamics](validation/gas_hydro.md) |
| Gas with gravity | smoke test only | smoke test only | yes | 1D and 2D: mass conservation and a finite energy log only (`other/test_diagnostics_dim_agnostic.py`); 3D: free-fall, Jeans (`gas/`) |
| Baryonic N-body particles (`Baryons`, `NBody`) | supported | supported | validated | smoke tests in 1D, 2D (`particle/test_particle_dim_agnostic.py`); Kepler orbit and field error in 3D only |
| Sink particles (`SinkNBody`) | no | no | yes | the constructor raises for `dim` != 3 (`Sink_N_Body.py`); only the analytic sink potential runs in 1D and 2D (`other/test_propagator_sink_low_dim.py`) |
| Rotation curves | no | no | yes | the classes behind `RotationCurves` assume 3D positions |
| Soliton initial profile (`packet_type` = path of a ground-state file) | warning | warning | yes | the profile and its mass are the 3D spherical ground state; other `dim` give a warning |
| Checkpoint, restart | 3D tested | 3D tested | yes | `other/test_restart_bitwise.py` runs in 3D |

Notes.

- Default packet parameters (`means`, `st_deviations`, `momenta`) have length 1, so for `dim` > 1 pass one value per dimension.
- Output of `max_locations.txt` depends on `dim`: header `# time, ix, x` (1D), `# time, ix, iy, x, y` (2D), `# time, ix, iy, iz, x, y, z` (3D).
- Laser and optics runs use 1D (slab) or 2D (beam) with `use_units=False`: see [Units-free mode](units_free_mode.md).

(sn-class)=
# Sinks (SinkNBody)

{py:class}`SinkNBody <schronos.Classes.Nbody_classes.Sink_N_Body.SinkNBody>` (`schronos/Classes/Nbody_classes/Sink_N_Body.py`) is a set of sink particles, each a massive black hole (BH) plus a reservoir of recently accreted mass. It is a subclass of {py:class}`NBody <schronos.Classes.Nbody_classes.NBody.NBody>`: the drift, the validation of the force grids and the substep rule are those of [Particles](../nbody_particles_class/index.md) ([drift](nb-drift)); the sink adds its own state (BH and reservoir masses), the way it acts on the other components (a Gaussian-smoothed analytic potential, not a deposited density), the way it feels them (the environment force smoothed by the same Gaussians plus the pull of the other sinks), three accretion channels (particles, gas, ULDM), the draining of the reservoir, merging, and the checkpoint entry. The same file holds `SinkFormationTracker` and `check_and_create_sinks`, which create sinks from particles and gas. The ULDM solver is the core of the code; the sinks are a supporting component.

The reservoir was introduced primarily as a numerical mass buffer. Its spatial distribution affects the gravitational potential. It has no calibration as a physical model of an accretion disc.

| Page | Content |
|---|---|
| this page | creation and ownership, life cycle, constructor, state, instance settings, public methods, checkpoint and `run_config.json`, relation to the other components |
| [Numerical scheme](numerics.md) | the sink as a Gaussian body (potential, force on the sink, pair force, energy), the drift and its call from `Evolution_Class`, the accretion channels, the reservoir, formation, merging, energy bookkeeping, limitations |
| [Performance and validation](performance_and_validation.md) | cost, five checked examples, tests, what is not verified |

See also: [Particles](../nbody_particles_class/index.md) (the base class; [deposit](nb-deposit), [cache](nb-cache), [reproducibility](nb-reproducibility)), [Sink formation](../sink_formation.md) (the `sink_formation` configuration and the formation procedure), [Simulation](sim-sink-formation) (`add_baryons`, the switches `sink_accretion`, `sink_accretion_uldm`, `sink_merging`, [accretion](sim-sink-accretion)), [Time evolution](ev-loop) (the loop, [one step](ev-order2), [time-centred force](ev-time-centred), [orders 4 and 6](ev-order46), [`use_gravity=False` and sinks](ev-use-gravity-sinks), [energy columns](ev-energy-diagnostics)), [Poisson solver and forces](prop-forces), [Diagnostics](diag-potential) (the sink terms of `W`, [`E_diss`](diag-dissipation)), [Gas](gas-class).

(sn-creation)=
## Creation, ownership and life cycle

Create a sink system with `SinkNBody(sim, N_sinks, initial_masses, initial_positions, initial_velocities, ...)` and register it with `sim.add_baryons(sink)` ([Simulation](sim-add-baryons)). See `examples/add_sink_after_relaxation.py` and `examples/uldm_accretion_bh.py`. With [sink formation](sn-formation) enabled, the evolution loop creates and registers a sink system when the first sink forms. Later formation events append sinks to that system through `add_new_sink`. You can also call `add_new_sink` directly on an existing system.

A simulation can run without sinks and supports at most one `SinkNBody` instance. `add_baryons` raises `ValueError` for a second one, `Evolution_Class.evolve` raises it if the list holds several, and a checkpoint with several is rejected on loading; several black holes are several sinks inside one object **[test: `test_sink_single_system.py`]**, **[test: `test_checkpoint_sink_state.py`]**. The simulation keeps the object in `sim.baryonic_matter`; `Evolution_Class.sink_system` points to the same object (set at the start of `evolve`, or when a sink forms).

| Stage | What happens | Who |
|---|---|---|
| formation | a density cell above the threshold consumes the particles and the gas around it and becomes a sink (`mass_bh` = the consumed mass, empty reservoir, centre-of-mass velocity) | `check_and_create_sinks`, `merge_or_create` |
| accretion of particles | captured particles are removed from their `Baryons` object; the mass goes to the reservoir | `accrete_from_baryons`, `sim.sink_accretion` |
| accretion of gas | Bondi(-Hoyle) mass from the gas cells around the sink goes to the reservoir | `accrete_from_gas`, `sim.sink_accretion` |
| absorption of ULDM | the wave functions lose density in the kernel of the sink; the mass goes to the BH (default) | `accrete_from_uldm`, `sim.sink_accretion` and `sim.sink_accretion_uldm` |
| reservoir drain | a fraction $1-e^{-\Delta t/\tau}$ of the reservoir moves to the BH | `drain_reservoir`, at the end of every accretion call |
| merging | two sinks closer than the merge radius (and bound) become one; `N` decreases | `merge_close_sinks` |
| end | a sink disappears only by merging; nothing else reduces `N` | |

The sinks are not part of the density: `_compute_total_density` does not add `deposit_to_grid()` of a sink; they enter the dynamics through an analytic potential `phi_sink` ([numerics](sn-source)). Class names decide in some places and `isinstance` in others: `Evolution_Class._is_sink_system` and `Diagnostics._is_sink_system` test that the lower-case class name starts with `sink`, while the force calls, the accretion and the formation use `isinstance(..., SinkNBody)`.

| User | What it does with the sinks |
|---|---|
| `Evolution_Class._compute_sink_potential_analytic_kspace` | builds `phi_sink` from `positions`, `mass_bh`, `mass_res`, `softening_bh`, `softening_cusp` of every sink system ([source](sn-source)) |
| `_evolve_order_2`, `_evolve_order_4`, `_evolve_order_6` | call `SinkNBody.drift(dt, forces_environment)` (or the time-centred environment force in order 2), the force grids without `phi_sink` ([drift](sn-drift)) |
| `_perform_sink_accretion` | `accrete_from_baryons`, `accrete_from_gas`, `accrete_from_uldm`, `drain_reservoir`, with the energy bookkeeping ([accretion](sn-accretion)) |
| `_perform_sink_merging`, `_check_and_form_sinks` | `merge_close_sinks`, `check_and_create_sinks`, `merge_or_create` ([merging](sn-merging), [formation](sn-formation)) |
| `Diagnostics._compute_potential_energy`, `_compute_kinetic_energy`, `compute_energy` | `potential_energy_analytic()` or the grid integral of `deposit_to_grid()` / `deposit_to_grid_smoothed()`; `kinetic_energy()`; the four `E_diss_*` totals ([energy](sn-energy)) |
| `Evolution_Class.evolve` | adds `deposit_to_grid()` of the sinks to the saved `total_density_snapshot_*` and `baryons_snapshot_*` ([outputs](ev-output-files)) |
| `checkpointing` | stores and restores the arrays, the scalars, the instance settings and the counters ([below](sn-checkpoint)) |
| `Simulation_Class` | `add_baryons`, the switches, `sink_formation`, `_validate_sink_config`, `_resolve_sink_thresholds` ([Sink formation](../sink_formation.md)) |

(sn-constructor)=
## Constructor

`SinkNBody(simulation, N_sinks, initial_masses, initial_positions, initial_velocities, capture_radius=None, softening_bh=None, softening_cusp=None, softening_length=None, reservoir_tau=10, smooth_force=True)`

| Argument | Type, shape | Unit (default units) | Meaning and checks |
|---|---|---|---|
| `simulation` | `Simulation_Class` | | passed to the `NBody` constructor: `dim == 3`, a positive integer `N` and valid `boundaries` ([Particles](nb-constructor)); stored as `sink.simulation` |
| `N_sinks` | int | 1 | number of sinks, at least 1 (`ValueError` from the `NBody` constructor, whose message says `N_particles` **[run]**); an empty sink system cannot be constructed |
| `initial_masses` | array `(N_sinks,)` | Msun | BH masses; finite and strictly positive, otherwise `ValueError` |
| `initial_positions` | array `(N_sinks, 3)` | kpc | finite; **not** wrapped into the box (a position outside the box is accepted **[run]**; every use takes the periodic image) |
| `initial_velocities` | array `(N_sinks, 3)` | kpc/Gyr | finite |
| `capture_radius` | float or `None` | kpc | radius for the capture of particles ([accretion](sn-accretion-particles)); `None`: $2.5\,\mathrm dx_\mathrm{min}$; finite and positive |
| `softening_length` | float or `None` | kpc | `None`: $1.5\,\mathrm dx_\mathrm{min}$; finite and positive; stored, and the default of `softening_bh` |
| `softening_bh` | float or `None` | kpc | Gaussian width $\sigma_\mathrm{BH}$ of the BH part; `None`: `softening_length` |
| `softening_cusp` | float or `None` | kpc | Gaussian width $\sigma_\mathrm{res}$ of the reservoir part; `None`: `softening_bh` ([reservoir](sn-reservoir)) |
| `reservoir_tau` | float or `None` | time units | reservoir to BH time scale, default 10 **Gyr** with physical units. Set this explicitly for a shorter drain time. `None`: $10\,h$ with $h$ = `sim.h` (0.01 for $h=10^{-3}$ **[run]**); finite and non-negative. Zero moves the entire reservoir only when `dt > 0`; a zero timestep leaves it unchanged |
| `smooth_force` | bool | | `True` (default): the sink feels the environment force smoothed by its own Gaussians ([force](sn-force)); `False`: it feels the force at a point; converted with `bool(...)`, so the string `"False"` gives `True` **[run]** |

$\mathrm dx_\mathrm{min}$ is `min(sim.dx)`. For $N_g=16$ on $[-10,10]^3$, the default capture radius is 3.125 kpc and both Gaussian widths are 1.875 kpc. The constructor copies the input arrays into `float64` CuPy arrays **[test: `test_sink_validation.py`]**. The simulation supplies the [units](sim-units) and the constants `sim.G`, `sim.c` and `sim.h_bar_tilde`.

(sn-state)=
## State variables and storage

| Attribute | Shape, type | Content |
|---|---|---|
| `positions`, `velocities` | `(N, 3)` CuPy `float64` | sink coordinates (kpc) and velocities |
| `mass_bh`, `mass_res`, `masses` | `(N,)` CuPy `float64` | BH mass, reservoir mass, and `masses = mass_bh + mass_res`; `masses` is a separate array, so code that changes `mass_bh` or `mass_res` has to update it too (the methods of the class do) |
| `mass_bh_pending`, `mass_res_pending` | `(N,)` CuPy `float64` | the part of the BH and reservoir masses below the floating-point resolution of `mass_bh`, `mass_res`; the exact mass is `mass_bh + mass_bh_pending` ([compensated pairs](sn-compensated)); not included in `masses` |
| `velocity_pending` | `(N, 3)` CuPy `float64` | the same for the velocity |
| `angular_momentum` | `(N, 3)` CuPy `float64` | orbital angular momentum $\mathbf L_s=\sum m(\mathbf r-\mathbf x_s)\times(\mathbf v-\mathbf v_s)$ of everything the sink took (capture, Bondi, ULDM absorption, formation, merge); passive bookkeeping, it does not act on the dynamics ([scheme](sn-angular-momentum)) |
| `N` | int | number of sinks (decreases by merging, increases with `add_new_sink`) |
| `smooth_force`, `capture_radius`, `softening_length`, `softening_bh`, `softening_cusp`, `reservoir_tau` | bool, floats | constructor values |
| `E_diss_kin_total`, `E_diss_kin_last`, `E_diss_formation_total`, `E_diss_merge_total`, `E_diss_uldm_total` | floats | cumulative energy totals and the last capture increment ([energy](sn-energy)) |
| `total_accreted_mass` | float | total mass credited by the three channels |
| `accretion_history` | list | one entry per accreting call: `(sink_index, mass)` for particles (one per sink and call), `("gas_bondi", dt, mass)`, `("uldm_absorption", dt, mass)` |
| `m_particle`, `name`, `_density_cache`, `_density_cache_valid` | float, str, ... | inherited from `NBody`: `m_particle` is $1/N$ (the constructor passes `total_mass=1.0`) and is not used by the sink code; `name` is `"baryons"`; `deposit_to_grid` of the sink does not use the cache |
| `_force_spectra` | tuple of 3 complex arrays or `None` | transient: the FFTs of the environment force grids during one `drift` call; `None` otherwise |

`positions` and `velocities` are plain attributes: assigned arrays are used as they are. After a run with $N$ sinks the state occupies 17 `float64` numbers per sink (136 bytes across the nine stored arrays). The transient `_force_spectra` are three `complex128` grids of $N_g^3$ cells (48 $N_g^3$ bytes) during a `smooth_force` drift. `pending_mass_total()` returns the sum of the two pending mass arrays as a float.

(sn-class-attributes)=
### Instance settings and counters

Set options on the registered sink system, for example `sink.bondi_local = True` or `sink.uldm_model = "hui"`. Unset options use the class defaults below. Checkpoints store the effective instance settings and counters listed in `INSTANCE_SETTINGS` and `INSTANCE_COUNTERS` ([checkpoint format](sn-checkpoint)).

| Name | Default | Meaning |
|---|---|---|
| `bondi_local` | `False` | `True`: Bondi-Hoyle rate with the local sound speed and the gas velocity relative to the sink ([gas](sn-accretion-gas)); `False`: constant `gas.cs` |
| `uldm_cross_section_scale` | 1.0 | multiplies the ULDM absorption cross section; 1 is the physical value, other values are artificial ([ULDM](sn-accretion-uldm)); finite and non-negative |
| `uldm_model` | `"area"` | `"area"` or `"hui"` (the latter is marked experimental in the docstring) |
| `uldm_kernel_sigma` | `None` | Gaussian width of the absorption kernel; `None`: `softening_bh` (`"area"`) or $2\,\mathrm dx_\mathrm{min}$ (`"hui"`); for `"hui"` set it in physical units, the default depends on the grid ([ULDM](sn-uldm-kernel)) |
| `uldm_min_speed` | 0.0 | `"hui"` only: minimum effective speed |
| `uldm_to_reservoir` | `False` | `True`: the absorbed mass goes to the reservoir instead of the BH |
| `E_diss_uldm_total` | 0.0 | energy booked at the ULDM absorption (counter) |
| `uldm_regularized_count`, `uldm_last_report` | 0, `None` | counters of the `"hui"` model and the report of the last absorption (counters) |

(sn-methods)=
## Public methods

| Method | Returns | Content |
|---|---|---|
| `drift(dt, potential_grid, first_step=False, last_step=False)` | `None` | `NBody.drift` after the environment force is prepared for the smoothing ([scheme](sn-drift)); `potential_grid` is a tuple of three force grids or a potential array |
| `deposit_to_grid(masses=None)` | `(N_g,) * 3` array | cloud-in-cell deposit of the sink masses (all, or the array `masses` given), no cache |
| `deposit_to_grid_smoothed()` | `(N_g,) * 3` array | the density of the two Gaussians at the exact sink position, built in Fourier space as the analytic potential is ([source](sn-source)); no CIC window |
| `potential_energy_analytic()` | float | sink-sink potential energy of the Gaussian bodies ([energy](sn-energy)) |
| `kinetic_energy()` | 0-dimensional CuPy array | $\tfrac12\sum_i M_i\lvert\mathbf v_i\rvert^2$ with the per-sink masses |
| `accrete_from_baryons(baryon_systems)` | int | captures particles; returns their number ([scheme](sn-accretion-particles)) |
| `accrete_from_gas(gas_system, dt, sound_speed=None, lam=None, rho_min_factor=2.0, conserve_momentum=True, use_reservoir=True, eddington_limit=False, eddington_efficiency=0.1)` | float | Bondi accretion, optionally capped at the Eddington rate; returns the mass ([scheme](sn-accretion-gas)) |
| `accrete_from_uldm(wave_functions, dt)` | float | absorption of ULDM; returns the mass credited ([scheme](sn-accretion-uldm)) |
| `drain_reservoir(dt, *, report_transfer=False)` | `None` or `float` | moves reservoir mass to the BH ([scheme](sn-reservoir)). With `report_transfer=True`, returns the transferred mass, including `0.0` for a zero timestep |
| `merge_close_sinks(r_merge=None, r_merge_cells=None, bound_check=True, v_factor=1.0, max_merges_per_call=None)` | `(n_merged, dE_diss)` | merging ([scheme](sn-merging)) |
| `add_new_sink(mass, position, velocity, angular_momentum=None)` | `None` | appends a sink with an empty reservoir (initial L zero by default); the inputs are validated and copied first |
| `merge_or_create(existing_sink_system, new_sinks_data, simulation)` (static) | `SinkNBody` | used by `Evolution_Class` after a formation ([formation](sn-formation)) |
| `pending_mass_total()` | float | sum of `mass_bh_pending` and `mass_res_pending` |

The remaining methods have underscore names: `_pair_accelerations`, `_reciprocal_environment_acceleration`, `_prepare_force_spectra`, `_force_grids_from_potential`, `_interpolate_force_trilinear` (overrides the `NBody` method: environment part plus the pair force, which is zero with `use_gravity=False`), `_softened_potential`, `_uldm_kernel_sigma`, `_ensure_pending`, `_check_uldm_state`. The module has the functions `softened_force_kernel(r, s)`, `hui_enhancement(xi)`, `effective_speed(...)`, `check_and_create_sinks(...)` and the class `SinkFormationTracker`, and private helpers (`_float_array`, `_scalar`, `_check_dt`, `_two_sum`, `_credit`, `_periodic_kernel`, `_interaction_matrix`, `_sink_pair_energy`, `_footprint_offsets`, `_is_collapsing`). Methods that `SinkNBody` inherits and does not override (for example `interpolate_force_from_grid`, `invalidate_density_cache`, `integrate_leapfrog`, `compute_rotation_curve`) are those of [Particles](nb-methods); `Diagnostics.compute_rotation_curves` skips sink systems. Every irreversible process (`accrete_from_gas`, `accrete_from_uldm`, `drain_reservoir`) requires `dt` finite and non-negative and checks it before changing anything (`ValueError`, also for `dt = -1` **[run]**, **[test: `test_sink_validation.py`]**).

(sn-checkpoint)=
## Checkpoint, run configuration and outputs

`checkpointing._save_component` writes `component_<i>_SinkNBody.npz` with the arrays `positions`, `velocities`, `mass_bh`, `mass_res`, `masses`, `mass_bh_pending`, `mass_res_pending`, `velocity_pending`, `angular_momentum` (zeros when absent in an older file), and puts into the manifest: `N`, `capture_radius`, `softening_length`, `softening_bh`, `softening_cusp`, `reservoir_tau`, the five `E_diss_*` values, `total_accreted_mass`, `accretion_history`, `smooth_force`, `settings` (the effective value of every name in `INSTANCE_SETTINGS`) and `counters` (`INSTANCE_COUNTERS`). `_restore_component` creates the object with `SinkNBody.__new__` (no constructor call, no validation) and sets the stored values, `m_particle = 1.0`, `name = "sinks"` and an empty density cache. A three-sink object with a reservoir, non-zero pending arrays, a history and non-default settings was saved, passed through `json`, and restored; compared attribute by attribute **[run]** ([example 5](sn-example-checkpoint)):

| Attribute | After restore |
|---|---|
| the nine arrays, `N`, the constructor scalars, `smooth_force`, the five `E_diss_*`, `total_accreted_mass`, `bondi_local`, `uldm_model`, `uldm_cross_section_scale`, `uldm_to_reservoir`, `uldm_regularized_count`, `uldm_last_report` | identical in value and type; the arrays bit for bit |
| `accretion_history` | equal in value; the tuples come back as lists (the manifest is JSON) |
| `_density_cache_valid` | `False` (set to `True` by hand in the original) |
| `m_particle`, `name` | 1.0 and `"sinks"` (the original had $1/N$ and `"baryons"`) |
| `softening_cusp` | stored value; a checkpoint keeps the value it was saved with, so a legacy checkpoint (saved with the old default `capture_radius`) behaves as before |
| `uldm_kernel_sigma`, `uldm_min_speed` | present as instance attributes (the original had them only as class defaults, with the same values) |
| a user attribute added to the object | not restored |

Besides the component, the manifest stores `sink_model_version` (2), `new_sink_settings` (the settings that sinks created later by formation receive, restored into `simulation._sink_instance_settings`, which `merge_or_create` applies) and the counters of the formation tracker (`sink_tracker.npy`, restored into the tracker by `enable_sink_particle_formation`). The switches `sink_accretion`, `sink_accretion_uldm`, `sink_merging`, `sink_merge_radius` and `baryon_time_centered_force` and the `sink_formation` dict are stored in the configuration. To resume a checkpoint with ULDM absorption enabled and no `sink_model_version`, explicitly pass `accept_legacy_uldm_model=True` to `Simulation_Class.from_checkpoint`. The resumed run uses the current absorption model. A resumed run was compared with an uninterrupted one in `test_checkpoint_sink_state.py` (relative differences below $10^{-12}$ for the wave field and tested sink arrays; the test also checks the cumulative counters), for a ULDM-absorbing sink in a small grid **[test: `test_checkpoint_sink_state.py`]**. This test does not cover restarts with simultaneous sink formation, gas and particles.

`run_config.json` lists the component as `{"type": "SinkNBody", "name": ..., "count": N}`. The sinks appear in the outputs as `K_baryons` (through `kinetic_energy()`), in `W_self`, `E_diss` of `energy.csv`, in the deposited densities of the snapshots, and (for one sink only) in `particle_trajectory.csv` ([Outputs](ev-output-files)); there is no file with sink masses or positions as a function of time. The optional per-event audit (`sim.audit_energy_events`) writes a row for every event with the changes of `M_bh`, `M_res`, `M_pending` and `K_sink` ([energy](sn-energy)).

(sn-relations)=
## Relation to the other components

- **`NBody`, `Baryons`.** `SinkNBody` inherits `NBody` (not `Baryons`): the constructor of `NBody` is called with `total_mass=1.0`, `NBody.drift` does the kick-drift with substeps ([Particles](nb-drift)), `_interpolate_force_trilinear` is overridden. `accrete_from_baryons` removes captured particles from a `Baryons` object by assigning shorter `positions`, `velocities`, a new `N` and invalidating the density cache of that object; formation does the same for all particles in the footprint.
- **`Fluid`.** The gas is a source of Bondi accretion and of formation; `accrete_from_gas` changes `gas.rho` and `gas.E` in the touched cells ([gas](gas-class)).
- **`Simulation_Class`.** Owns the list, validates the type and the single system; the switches and `sink_formation` ([Simulation](sim-sink-formation)).
- **`Evolution_Class`.** Builds `phi_sink`, passes the environment force grids to the sinks, performs accretion, merging and formation before the evolution step ([Time evolution](ev-loop)).
- **`Propagator_Class`.** The Poisson solver does not see the sinks (they are not in `total_density`); `phi_sink` is added to the potential of the wave functions in the kick, and `compute_force_grids_from_potential` provides the force grids ([Poisson solver and forces](prop-forces)). With `use_gravity=False` the sink potential and the sink-sink pair force are zero ([Evolution](ev-use-gravity-sinks)).
- **`Diagnostics_Class`.** Reads `kinetic_energy()`, `potential_energy_analytic()`, `deposit_to_grid_smoothed()` or `deposit_to_grid()`, the `E_diss_*` totals ([Diagnostics](diag-potential)).
- **`Scribe_Class`.** Writes `run_config.json` and the energy file; it has no sink-specific output.

```{toctree}
:hidden:

numerics
performance_and_validation
```

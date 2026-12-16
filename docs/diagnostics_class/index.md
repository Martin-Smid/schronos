(diag-class)=
# Diagnostics

{py:class}`Diagnostics <schronos.Classes.Diagnostics_Class.Diagnostics>` (`schronos/Classes/Diagnostics_Class.py`) evaluates the energies, the radial density profile and the rotation curves of
the current state. It writes nothing: the results go to {py:class}`Scribe <schronos.Classes.Scribe_Class.Scribe>` ([Scribe](../scribe_class/index.md)) through `Evolution_Class`. The user-level
definitions of the energy columns are on [Energy diagnostics](ev-energy-diagnostics); this reference gives the methods, the formulas as the code evaluates them, the units and the cost.


| Page | Content |
|---|---|
| this page | creation, interface, every method, radial profile and rotation curves |
| [Equations](equations.md) | kinetic and potential energy, `U_iso`, `E_diss`, sources, units |
| [Performance and validation](performance_and_validation.md) | cost, dependence on `dim`, an analytic example, public tests and output limits |

See also: [Time evolution](ev-class) (who calls it and when), [Propagators](prop-poisson) (the Poisson solver that gives $\phi_w$), [Rotation curves](../rotation_curves.md), [API reference](../api.md) (autodoc).

(diag-creation)=
## Creation and ownership

`Evolution_Class.__init__` creates `self.diagnostics = Diagnostics(simulation, propagator, self._compute_sink_potential_analytic_kspace)`; it exists only after `initialize_simulation()`
(see [Initialization](ev-init)). The arguments are `simulation`, `propagator` and `sink_potential`, a callable without arguments that returns the analytic potential of all sinks on the grid. The constructor retains these references and creates `RotationCurves(simulation)`.
Evolution reconstructs Diagnostics on restart. The checkpoint restores the cumulative sponge and sink energy counters.
`analytic_sink_energy` defaults to `False` and is a runtime setting.

(diag-interface)=
## The interface to Evolution and Scribe

`Evolution_Class.compute_total_energy` calls `compute_energy`, keeps `K_flow`, `U_quantum`, `K_baryons`, `W_self`, `W_static` as attributes and passes the log fields as floats to
`Scribe.log_energy_detailed`, which forms `E_total`, `W_over_E` and `E_tot_cons`. `Evolution_Class._grid_energy` (the energy of everything on the grid, used to book the energy removed by ULDM accretion
and by the sponge when sinks exist) calls `compute_energy` without `current_time`.

(diag-methods)=
## Methods

| Method | Inputs | Output | Called |
|---|---|---|---|
| `compute_energy(wave_functions, total_density, current_time=None)` | list of wave functions (objects with `.psi` and `calculate_density()`); `total_density`: CuPy `float64` grid, shape `(N,) * dim`, density without sinks; `current_time` is **not used** (kept for old callers) | dictionary with the keys `K_total, W, U_iso, K_flow, U_quantum, K_baryons, W_self, W_static, U_self, E_diss` (CuPy 0-d arrays or Python floats; Evolution converts all to `float`) | `Evolution_Class.compute_total_energy` (every energy record), `_grid_energy` |
| `_compute_kinetic_energy(wave_functions)` | wave functions | tuple `(K_flow, U_quantum, K_baryons)`; also stores them and `last_kinetic_energy` on the object | `compute_energy`; Evolution's `_compute_kinetic_energy` wrapper |
| `_compute_potential_energy(wave_functions, total_density, current_time=None)` | as above; `wave_functions` and `current_time` are **not used** (kept for old callers) | tuple `(W_self, W_static, W_total)`; also stores `W_self`, `W_static` on the object | `compute_energy`; Evolution's `_compute_potential_energy` wrapper |
| `compute_radial_profile(total_density, *center, Nbins=250)` | density grid; one centre-cell index per dimension | `(bin_centers, rho_avg)`, NumPy arrays; **returns, does not save** | `Evolution_Class._compute_and_save_radial_profile` |
| `compute_rotation_curves(nbins=40, rmax=None, zmax_gas=1.0, zmax_stars=2.0, mass_fraction=0.5)` | none of the state is passed in; reads `simulation.baryonic_matter` | generator of dictionaries `component_name, R_centers, vphi_mean, vphi_std, weights, frame` | `Evolution_Class._compute_and_save_rotation_curves` |
| `_is_sink_system(component)`, `_is_gas_system(component)` | a baryonic system | `class name.lower().startswith("sink")`; `class name.lower() == "fluid"` | internally (`_is_gas_system` also decides which systems enter `U_iso`), and by Evolution (`_is_sink_system` in `_book_sponge_energy`) |

Attributes: `simulation`, `propagator`, `sink_potential` (constructor arguments); `last_kinetic_energy` (`K_flow + U_quantum + K_baryons` of the last kinetic evaluation, read by
`Evolution_Class.last_kinetic_energy`); `analytic_sink_energy` (switch, below); `rotation_curves` (a `RotationCurves` object); `rotation_errors` (number of rotation curves that failed and were skipped; summarized by Evolution at the end of the run); `K_flow`, `U_quantum`, `K_baryons` (set by the
kinetic part) and `W_self`, `W_static` (set by the potential part; they are CuPy 0-d arrays).


(diag-radial)=
## Radial profile

`compute_radial_profile` uses the peak-density cell supplied by Evolution as its centre. It forms minimum-image distances along the simulation axes and bins them using `[0] + geomspace(0.003, 0.95 * 0.5 * min(box), Nbins)`. The first bin includes zero, and subsequent bins have an open lower edge and a closed upper edge. The result contains arithmetic bin centres and mean densities for occupied bins. The radius and density grids, each with $N^\mathtt{dim}$ values, are copied to the host for NumPy binning.

## Optional diagnostics

Set `sim.evolution.log_extra_diagnostics = True` after initialization to append a row to `extra_diagnostics.csv` at each energy record. The default is `False`.

| Method | Output |
|---|---|
| `center_of_mass(density)` | Periodic centre of mass, one coordinate per axis. The circular-mean estimate and unwrapping are intended for compact distributions. |
| `momentum_wave(wave_functions)` | Spectral linear momentum of the wave functions, one component per axis. |
| `angular_momentum_wave(wave_functions, origin=None)` | Wave angular momentum about the supplied origin or the coordinate origin. Returns scalar $L_z$ in 2D and three components in 3D. A compact body away from the periodic boundary gives a meaningful measurement. |
| `extra_diagnostics(wave_functions, total_density)` | Flat dictionary with `com_*` from the supplied density, `P_*` from the waves, and `L_z` in 2D or `L_x`, `L_y`, `L_z` in 3D. |

(diag-rotation)=
## Rotation curves

Evolution writes rotation curves in 3D only. `compute_rotation_curves` loops over `simulation.baryonic_matter`; sink systems are skipped. A gas system (class `Fluid`) uses `RotationCurves.gas_data` and `zmax_gas`; any other
system with `positions` and `m_particle` uses `baryon_data` and `zmax_stars`; others are skipped. Names come from the `name` attribute (or `baryons_<i>`) and get `_<i>` appended if
not unique. `RotationCurves.calculate(data, nbins, rmax, zmax, mass_fraction)` finds the component's own centre, bulk velocity and axis and returns $R$, mean and standard deviation of
$v_\phi$, the weights and the `frame` dictionary (see [Rotation curves](../rotation_curves.md)). An exception inside one component is caught and printed as
`[Diagnostics] Warning: rotation curve for <name>: <error>`; the loop continues and that component has no rows for that time.


```{toctree}
:hidden:

equations
performance_and_validation
```

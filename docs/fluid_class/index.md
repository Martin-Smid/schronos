(gas-class)=
# Gas (Fluid)

`Fluid` evolves a compressible ideal gas on the simulation's periodic grid. It stores density, velocity and total energy density as CuPy `float64` arrays. Gravity couples the gas to the wave fields, particles and sinks. Exponential cooling is optional. See the [numerical scheme](numerics.md) and [validation examples](performance_and_validation.md).

(gas-creation)=
## Creation and ownership

Construct the gas with the same `Simulation_Class` instance that will evolve it, then register it with `sim.add_baryons(gas)`. Register it before initialization if automatic sink thresholds should use its reference sound speed. Use `order_of_evolution=2` for runs with gas. The gas contributes its density to the Poisson solve. The default coupled integrator advances all gas densities before the common end-of-step gravity solve. See [Simulation](sim-add-baryons) and [gravity windows](gas-drift).

(gas-constructor)=
## Constructor

```python
Fluid(
    simulation, total_mass=None, rho=None, vx=None, vy=None, vz=None, v=None,
    cs=1.0, cfl=0.4, rho_floor=1e-12, max_substeps=100, name="gas",
    gamma=5/3, tcool=None, e_floor=1e-10, sweep_order=None,
    riemann_solver=None, time_integrator=None, limiter=None,
)
```

| Argument | Meaning |
|---|---|
| `total_mass` or `rho` | Supply exactly one. A total mass gives uniform density $M/(N^{\mathrm{dim}}\,\mathrm dV)$. A density field must have shape `(N,) * dim` with finite positive entries. |
| `v` or `vx, vy, vz` | Use a list or tuple of `dim` velocity arrays or supply named components. The default is zero velocity. Each array must have the density shape. Active components must be finite. |
| `cs` | Finite nonnegative reference sound speed. Sets the initial internal energy and provides a reference for sink routines. |
| `cfl`, `max_substeps` | Courant number in $(0,1]$ and a positive substep limit for one gravity window. |
| `rho_floor`, `e_floor` | Finite density and specific internal energy floors. The density floor must be positive. The energy floor can be zero. |
| `gamma`, `tcool` | Finite adiabatic index above one and optional finite positive cooling time. |
| `name` | Component label used in the run configuration, checkpoints and rotation curves. |
| `sweep_order`, `riemann_solver`, `time_integrator`, `limiter` | `None` selects `alternate`, `hllc`, `rk2` and `vanleer`, respectively. See [numerical options](gas-numerics-switches). |

The constructor copies input arrays and checks the per-axis grid spacings. It reads a list or tuple from `simulation.dx` or derives the spacings from the box bounds. The minimum spacing sets the CFL limit.

(gas-state)=
## State and units

`rho` is the mass density. `vel` contains one array per active axis. The first three active arrays are also exposed as `vx`, `vy`, and `vz`; hydro fills unused named components with zeros. Hydro replaces state arrays as it advances. When editing velocities, modify the current arrays in place to keep `vel` and the named components in sync.

`E` is total energy density, $E=\rho e+\tfrac12\rho|\mathbf v|^2$. The constructor uses a uniform specific internal energy $e_0=\texttt{cs}^2/[\gamma(\gamma-1)]$. To initialize a pressure field, set `gas.E = pressure / (gas.gamma - 1) + 0.5 * gas.rho * sum(u**2 for u in gas.vel)`. The solver applies the internal energy floor when evaluating pressure. The stored `cs` remains the reference value passed at construction.

With the [default units](sim-units), density is in Msun/kpc³, velocity is in kpc/Gyr, time is in Gyr, and energy density and pressure are in Msun/(kpc Gyr²). Integrated energy is in Msun kpc²/Gyr². Set `use_units=False` for a dimensionless calculation with $G=1$.

(gas-methods)=
## Public methods

| Method | Result |
|---|---|
| `drift(dt, potential_grid, first_step=False, last_step=False)` | Advances the gas. Pass acceleration grids as a tuple or list, or pass a potential array for periodic centered differences. The compatibility flags are ignored. |
| `deposit_to_grid()` | Returns the current `rho` array directly. |
| `total_mass()` | Returns $\sum\rho\,\mathrm dV$. |
| `total_momentum()` | Returns three components of $\sum\rho\mathbf v\,\mathrm dV$, with zeros for absent axes. |
| `kinetic_energy()`, `internal_energy()` | Return the volume integrals of kinetic energy and floored internal energy. |
| `total_energy_components()` | Returns the pair `(K, U)`. |
| `compute_rotation_curve(nbins=40, center=None, zmax=None, rmax=None, axis=None, mass_fraction=0.5, mass_weighted=True)` | Returns the [rotation curve](gas-rotation). |

A drift can raise after some kicks or substeps have modified the state. If you change the timestep after such a failure, start from a saved state. See [CFL substeps](gas-substeps).

(gas-rotation)=
## Rotation curve

Rotation curves require a 3D grid. `compute_rotation_curve` uses grid cell positions and gas velocities and returns four NumPy arrays for bin centers, mean azimuthal velocity, its standard deviation and bin weights. The default uses cell mass $\rho\,\mathrm dV$ as the weight. Set `mass_weighted=False` for unit weights. Run diagnostics write the gas curve under `gas.name`. See [Rotation curves](../rotation_curves.md).

(gas-checkpoint)=
## Checkpoints and output

A checkpoint stores `rho`, `vx`, `vy`, `vz` and `E` in `component_<i>_Fluid.npz`. Its metadata holds the physical and CFL settings, `E_radiated`, `E_guard_injected`, the four numerical options and the hydro substep count. In alternating mode, the count's parity determines the next sweep direction. Restoration rebuilds grid information from the simulation. The integrator sets the potential and refresh callback again when needed.

An older checkpoint without the hydro scheme and count issues a warning and starts at count zero with the current defaults. An absent guard counter defaults to zero. Gravity and checkpoint velocity storage cover at most three axes. For loading, resuming and extending a run, see [Run modes and restarts](../run_modes.md).

Gas density contributes to baryonic and total density snapshots. The energy log includes gas kinetic energy in `K_baryons` and its floored internal energy in `U_iso`. Cooling losses and energy added by the gravity guard are tracked on the component in `E_radiated` and `E_guard_injected`. The logged `E_tot_cons` excludes these corrections.

(gas-sinks)=
## Relation to sinks

Gas contributes to sink formation and accretion in 3D. Sink routines update the gas density and energy and transfer the removed mass and its momentum to the sink. Gas feels the resulting sink potential through the simulation's force grid. Automatic thresholds can use the reference `gas.cs` or local gas thermodynamics, depending on the configuration. See [Sink formation](../sink_formation.md).

(gas-free-fall)=
## `free_fall_estimate`

`free_fall_estimate(mass, radius, G=None, steps_per_t_ff=100, print_summary=True)` estimates the collapse time of a pressure-free uniform sphere:

$$
\rho_0=\frac{3M}{4\pi R^3},\qquad t_\mathrm{ff}=\sqrt{\frac{3\pi}{32G\rho_0}}.
$$

It returns `rho0`, `t_ff`, `h=t_ff/steps_per_t_ff`, `total_time=1.3*t_ff` and `steps=round(1.3*steps_per_t_ff)`. Use positive finite mass, radius and gravitational constant and a positive integer step count. The default $G$ gives times in Gyr for Msun and kpc inputs. Pass `G=1` for dimensionless calculations. A $10^{11}$ Msun sphere of radius 5 kpc gives about 18.5 Myr. See the [collapse test](gas-example-collapse) for the corresponding periodic-grid setup.

```{toctree}
:hidden:

numerics
performance_and_validation
```

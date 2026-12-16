(nb-class)=
# Particles (NBody, Baryons)

{py:class}`NBody <schronos.Classes.Nbody_classes.NBody.NBody>` (`schronos/Classes/Nbody_classes/NBody.py`) provides particle-mesh mechanics in 1D, 2D and 3D. It stores positions and velocities of $N$ equal-mass particles on the GPU (CuPy `float64`), deposits them on the simulation grid, interpolates a force from the grid to the particles and advances them in time. {py:class}`Baryons <schronos.Classes.Nbody_classes.Baryonic_N_body.Baryons>` (`schronos/Classes/Nbody_classes/Baryonic_N_body.py`) is the particle component the user creates: it adds the initial profiles (Hernquist sphere, uniform, clumps, ring, disk, file) to the `NBody` mechanics. The particles form a collisionless particle-mesh component coupled gravitationally to the ULDM field and to the other simulated matter components: their mass is deposited on the grid and contributes to the gravitational potential, and each particle is accelerated by the grid force interpolated to its position. The grid spacing limits the spatial resolution of particle gravity. A particle is a test particle only when its mass is negligible against the other sources (the tests use $1$ Msun). The ULDM solver is the core of the code; the particles are a supporting component.

The numerical regression scripts include `test_particle_dim_agnostic.py` for 1D, 2D and 3D and `test_cosmology_particles.py` for comoving particle growth. Measurements marked **[run]** are from the notebook runs described at each result.

| Page | Content |
|---|---|
| this page | creation and ownership, constructor, initial profiles, state variables, cache, reproducibility, public methods, rotation curve, checkpoint and outputs, relation to sinks and gas |
| [Numerical scheme](numerics.md) | the grid convention, `deposit_to_grid`, the force interpolation, one `drift` call, the KDK method, how `Evolution_Class` calls it, conservation, limitations |
| [Performance and validation](performance_and_validation.md) | cost, five examples, test coverage and validation limits |

See also: [Simulation](sim-add-baryons) (`add_baryons`, [legacy `baryonic_model`](sim-baryonic-model)), [Time evolution](ev-class) (who calls the particles, [one step](ev-order2), [time-centred force](ev-time-centred), [orders 4 and 6](ev-order46), [trajectory of one particle](ev-trajectory)), [Poisson solver and forces](prop-forces) (the force grids the particles receive), [Diagnostics](diag-class) (`K_baryons`, [rotation curves](diag-rotation)), [Rotation curves](../rotation_curves.md), [Gas](gas-class), [Sink formation](../sink_formation.md).

(nb-creation)=
## Creation and ownership

In non-cosmological runs, the user creates a `Baryons` object with the simulation as its first argument and registers it with `sim.add_baryons(particles)`; `add_baryons` accepts `Baryons`, `Fluid` and `SinkNBody` (any other type raises `TypeError`) and requires that the object was built with the same `Simulation_Class` instance (`ValueError` otherwise), see [Simulation](sim-add-baryons). The simulation keeps the object in the list `sim.baryonic_matter`; the object keeps a reference to the simulation (`particles.simulation`). Several `Baryons` objects can be attached; each is a separate component with its own `m_particle`. The legacy argument `Simulation_Class(baryonic_model="<profile>")` creates one `Baryons(self, N_particles=5000, total_mass=53090, init_profile=<profile>)` (the mass per particle is then 10.618 Msun **[run]**); it was run for all of `hernquist`, `uniform`, `cold_clump`, `ring` (a stationary ring, zero velocities), `spherical_clump` and `disk` **[run]**. For fixed-step and adaptive cosmology, register collisionless `NBody` components with the same method. See [comoving particle evolution](nb-cosmology) and [Cosmology](../cosmology.md).

| User | What it does with the particles |
|---|---|
| `Evolution_Class._compute_total_density` | adds `deposit_to_grid()` of every non-sink component to the density that sources gravity |
| `_evolve_order_2`, `_evolve_order_4`, `_evolve_order_6` | build the force grids from that density and call `drift(dt, potential_grid, first_step, last_step)` ([how](nb-evolution-calls)) |
| `_time_centered_forces` | with `sim.baryon_time_centered_force` saves and restores `positions` and `velocities` around a trial `drift` and calls `invalidate_density_cache()` ([time-centred force](ev-time-centred)) |
| `Evolution_Class.evolve` | with exactly one component that has `N == 1`, logs `positions[0]` ([trajectory](ev-trajectory)); at every save step deposits all components into `baryons_snapshot_…` |
| `Diagnostics._compute_kinetic_energy` | `kinetic_energy()` of every component that has it goes to `K_baryons` ([Diagnostics](diag-kinetic)) |
| `Diagnostics.compute_rotation_curves` | `RotationCurves.baryon_data(component)` for every component that is neither gas nor sink and has `positions` and `m_particle` ([Diagnostics](diag-rotation)) |
| `Scribe`, `checkpointing` | `run_config.json` lists type, name and `N`; the checkpoint stores the arrays ([below](nb-checkpoint)) |
| `SinkNBody`, `Simulation_Class` | sink accretion reads and removes particles; the automatic sink threshold reads `N` and `velocities` ([Sink formation](../sink_formation.md)) |

`Evolution_Class` recognizes a sink by the class name starting with `sink` (and calls `SinkNBody.drift` through `isinstance`), a gas system by the class name `fluid`; the other components, `Baryons` among them, get the particle treatment of this page.

(nb-constructor)=
## Constructor

`NBody(simulation, N_particles, total_mass)` initializes zero-filled particle arrays. Set their contents before starting a run. `Baryons` adds the profile options below.

`Baryons(simulation, N_particles, total_mass, init_profile="hernquist", scale_radius=0.5, center=None, velocity=None, momenta=None, radius=None, truncation_radius=None, vel_sigma=0.0, pos_sigma=None, **kwargs)`

| Argument | Type, shape | Unit (default units) | Meaning and checks |
|---|---|---|---|
| `simulation` | `Simulation_Class` | | must have `dim` 1, 2 or 3, a positive integer `N` and `boundaries` of `dim` finite pairs with high > low (`ValueError` otherwise); stored as `particles.simulation` |
| `N_particles` | int | 1 | number of particles $N\ge1$ (a `bool`, a float or a number below 1 raises `ValueError`); the arrays are `(N, dim)` |
| `total_mass` | float | Msun | finite and positive (`ValueError` otherwise); the mass of one particle is `m_particle = total_mass / N_particles` (all particles have the same mass) |
| `init_profile` | str | | one of the profiles [below](nb-profiles); any other string raises `ValueError` |
| `scale_radius` | float | kpc | Hernquist scale radius $a$, default 0.5; used (and checked to be positive) by `hernquist` only |
| `center` | `dim` numbers or `None` | kpc | centre of the profile; `None`: the centre of the box, $(x_\mathrm{min}+x_\mathrm{max})/2$ per axis; `dim` finite numbers, otherwise `ValueError` |
| `velocity` | `dim` numbers; one number for `ring`; or `None` | kpc/Gyr | bulk velocity (tangential speed for `ring`); `None` is zero; non-finite values or a wrong shape raise `ValueError` |
| `momenta` | `dim` numbers or `None` | Msun kpc/Gyr | momentum **per particle**, converted once, here, to `velocity = momenta / m_particle`; together with `velocity` it raises `ValueError`; not accepted for `ring` (`ValueError`) |
| `radius` | float or `None` | kpc | radius of `ring` and `spherical_clump`, scale radius of `disk` (positive, `ValueError` otherwise), truncation radius of `hernquist` when `truncation_radius` is `None` |
| `truncation_radius` | float or `None` | kpc | outer radius of the Hernquist sphere (positive); `None`: no truncation |
| `vel_sigma` | float | kpc/Gyr (km/s for `disk`) | one-sigma dispersion of random velocities, finite and non-negative, default 0; the components it acts on depend on the profile |
| `pos_sigma` | float or `None` | kpc | Gaussian width of the main clump of `cold_clump` (non-negative); `None`: $0.2\,\mathrm dx$ |
| `**kwargs` | | | profile-specific keywords (below); keywords outside the selected profile raise `ValueError` |

Default `radius` when `None`: `ring` 0.05, `spherical_clump` 0.1, `disk` 0.1 kpc (the profile initializer methods have their own defaults when called directly, see below). Units are those of the simulation ([Units](sim-units)): by default kpc, Gyr, Msun, so positions in kpc, velocities in kpc/Gyr ($1\ \mathrm{km/s}=1.0227\ \mathrm{kpc/Gyr}$), the density in solar masses per $\mathrm{kpc}^{\mathrm{dim}}$. Only the profile that uses a named argument applies its profile-specific checks.

A constructed component always has $N\ge1$. A component with $N=0$ (all particles removed by sink accretion) can exist during a run: `drift` returns without work, `deposit_to_grid()` returns a zero grid and `kinetic_energy()` is 0 **[run]**, **[test: `test_particle_nbody_baryons.py`]**.

The random numbers come from the global CuPy generator (`cp.random`); there is no seed argument ([Reproducibility](nb-reproducibility)). `ring` and `from_file` positions are deterministic.

(nb-profiles)=
## Initial profiles

Each profile fills `positions` and `velocities`, invalidates the density cache and does not change `m_particle` (except `from_file`). In all formulas $\mathbf c$ is `center`, $u$ a uniform random number in $[0,1)$ and $\mathbf v_0$ the bulk velocity. The velocity prescriptions are not equilibrium distribution functions: none of the profiles solves for the potential in which the particles will move, so a generated component is in general not in dynamical equilibrium.

| `init_profile` | Positions | Velocities | Keywords |
|---|---|---|---|
| `hernquist` | radius from the inverse cumulative mass, isotropic direction; $\mathbf c$ added; not wrapped into the box | $\mathbf v_0$, plus $\mathcal N(0,\sigma^2)$ per component if `vel_sigma` > 0; a rotation is added only by a direct call of `initialize_hernquist` | none |
| `uniform` | uniform in the box, independent per axis | $\mathbf v_0$ (default 0), plus $\mathcal N(0,\sigma^2)$ per component if `vel_sigma` > 0 | none |
| `cold_clump` | Gaussian of width `pos_sigma` around $\mathbf c$ for the first $N_\mathrm{main}$ particles, wrapped; uniform in the box for the rest | $\mathbf v_0$ plus $\mathcal N(0,\sigma^2)$ per component for **all** particles | `frac_main` (0.9), `as_momenta` (False) |
| `ring` | $N$ points on a circle of radius `radius`, equally spaced in angle; not wrapped | $v\,\hat{\mathbf t}$ with a scalar $v$ (default 0) plus $\mathcal N(0,\sigma^2)$ per component | `plane` (`"xy"`) |
| `spherical_clump` | uniform in a ball of radius `radius`; wrapped | $\mathbf v_0$ plus $\mathcal N(0,\sigma^2)$ on each axis except $z$ in 3D | none |
| `disk` | radial law $\propto R\,e^{-R/R_d}$, exponential height; $\mathbf c$ added; not wrapped | flat rotation, $\mathbf v_0$ added, vertical dispersion | none |
| `from_file` | read from a binary file, scaled, shifted by $\mathbf c$, wrapped | read from the file and scaled | `file_path`, `apply_center_offset`, `dist_factor`, `vel_factor` |

**`hernquist`.** The Hernquist cumulative mass $M(<r)/M=r^2/(r+a)^2$ is inverted: $r=a\sqrt u/(1-\sqrt u)$. With a truncation radius $r_\mathrm{max}$ the random number is drawn from $[0,\,r_\mathrm{max}^2/(r_\mathrm{max}+a)^2)$, which samples the Hernquist distribution conditioned on $r<r_\mathrm{max}$ (the normalized radial law inside the truncation radius); a final `minimum(r, r_max)` guards the rounding. `total_mass` is the mass of the generated component: with truncation it is the mass of the truncated sphere, not of the full Hernquist profile. Directions are isotropic. In 1D and 2D the sampler uses the radial law of the 3D profile. The default radius is unbounded. Deposition and force interpolation use periodic images without modifying the stored coordinates. Drift wraps the stored coordinates. For a centred sphere, truncating at half the shortest box width keeps all particles inside the box.

*Rotation.* In 3D, set `angular_momentum` and `rotation_axis` by calling `initialize_hernquist(center, velocity, vel_sigma=0.0, angular_momentum=None, rotation_axis=None)` for a direct call (the profile arguments `scale_radius` and `truncation_radius` are then read from the object). With $\mathbf n$ the unit rotation axis (any non-zero vector, normalized; default $z$) and $\mathbf r_\perp=\mathbf r-(\mathbf r\cdot\mathbf n)\mathbf n$ the position relative to $\mathbf c$ perpendicular to the axis, the added velocity is

$$
\mathbf v_\mathrm{rot}=j\,\frac{\mathbf n\times\mathbf r_\perp}{(\lvert\mathbf r_\perp\rvert+\epsilon)^2},\qquad \epsilon=10^{-10},
$$

For signed specific angular momentum $j$ (length²/time), the speed approaches $|j|/|\mathbf r_\perp|$ when $|\mathbf r_\perp|\gg\epsilon$. The regularization gives zero velocity on the axis. The initializer adds rotation to the bulk velocity before adding Gaussian noise. A zero or non-finite rotation axis raises an error before particle state changes.

**`uniform`.** Positions are uniform in the box; the velocities are $\mathbf v_0$ (zero by default) plus $\mathcal N(0,\sigma^2)$ with $\sigma=$ `vel_sigma` (zero by default: there is no implicit dispersion). With `momenta` the bulk velocity is `momenta / m_particle`. The uniform profile uses the entire box.

**`cold_clump`.** $N_\mathrm{main}=\max\big(1,\mathrm{round}(\texttt{frac\_main}\cdot N)\big)$ with `frac_main` in $[0,1]$ (outside it `ValueError`): `frac_main = 1` leaves no background particle and `frac_main = 0` still gives one main-clump particle. The main clump is Gaussian with width `pos_sigma` (default $0.2\,\mathrm dx$, $\mathrm dx$ the spacing of the first axis), wrapped; the rest are uniform in the box. All particles get the bulk velocity plus the Gaussian noise. Momentum can be given in two ways: `momenta=p` (the constructor divides by `m_particle`) or `velocity=p` with `as_momenta=True` (the initializer divides by `m_particle`); combining `momenta` with `as_momenta=True` raises `ValueError`, so the conversion happens once **[test: `test_particle_nbody_baryons.py`]**.

(nb-ring)=
**`ring`.** Particles are equally spaced in angle. A 2D ring uses the `xy` plane. A 3D ring supports `xy`, `xz` and `yz`. For positive scalar speed, angular momentum points along $+\hat{\mathbf z}$, $-\hat{\mathbf y}$ and $+\hat{\mathbf x}$, respectively. Speed defaults to zero. A negative scalar reverses the direction. Vectors and `momenta` raise `ValueError`. Optional Gaussian velocity noise leaves positions deterministic.

**`spherical_clump`.** Isotropic directions and radii $Ru^{1/\mathrm{dim}}$ produce uniform density inside the clump. The initializer wraps positions and adds Gaussian velocity noise on every axis except $z$ in 3D.

**`disk`.** `radius` is the scale radius $R_d$. The surface density is $\Sigma(R)\propto e^{-R/R_d}$, so the probability density of the cylindrical radius is

$$
p(R)=\frac{R}{R_d^2}\,e^{-R/R_d},\qquad P(<R)=1-e^{-R/R_d}\Big(1+\frac{R}{R_d}\Big),\qquad \langle R\rangle=2R_d,
$$

The sampler uses a Gamma distribution with shape 2 and scale $R_d$ in 2D and 3D. In 3D, heights follow a two-sided exponential with scale 0.1 kpc, and `vel_sigma` adds vertical Gaussian dispersion. In 2D, positions and rotation lie in the $xy$ plane, with no velocity dispersion. The prescribed tangential speed is 200 km/s by default. The fixed factor 1.0227 converts the speed and vertical dispersion to kpc/Gyr regardless of the simulation units. The constructor defaults to $R_d=0.1$ kpc. Call `initialize_exponential_disk` directly to set `height` or `circular_velocity`. Its default radius is 1.0 kpc. See [the sampling example](nb-example-disk).

**`from_file`.** The raw `float64` file contains a positive mass per particle, then $2\,\mathrm{dim}$ blocks of $n$ values. Positions come first, followed by velocities, each in coordinate order. The initializer loads the first $N$ entries of each block, scales positions by a positive `dist_factor` and velocities by a finite `vel_factor`, then wraps positions. The file mass replaces `m_particle`. The constructor adds `center` to the scaled positions by default. A direct call to `initialize_from_file` defaults to `apply_center_offset=False`. Invalid layout, too few particles, an invalid mass or scale factor, or non-finite values in the selected scaled data raise `ValueError` before the particle state changes. A missing file raises `FileNotFoundError`.

(nb-state)=
## State variables and storage

| Attribute | Shape, type | Content |
|---|---|---|
| `positions` | `(N, dim)` CuPy `float64` | particle coordinates; `drift` wraps them into the box, the initializers wrap only some profiles ([profiles](nb-profiles)) |
| `velocities` | `(N, dim)` CuPy `float64` | particle velocities in ordinary runs, specific canonical momenta in both cosmology modes |
| `dim` | int | number of columns in `positions` |
| `N` | int | number of particles (the sink code can reduce it together with the arrays, down to 0) |
| `m_particle` | float | mass of one particle, Msun |
| `name` | str | `"baryons"`; label for rotation curves, `run_config.json` and the checkpoint |
| `simulation` | `Simulation_Class` | the owner |
| `scale_radius`, `truncation_radius` | float, float or `None` | constructor values (`Baryons` only; the truncation radius is `radius` if `truncation_radius` was `None`) |
| `_density_cache`, `_density_cache_valid` | CuPy array or `None`, bool | the last deposited density and whether it may be reused ([below](nb-cache)) |

The arrays are created by the constructor and not shared with the arguments (the constructor takes numbers and tuples only). `positions` and `velocities` are plain attributes: a user may assign new arrays (as `examples/dwarf_sandbox.py` does after construction) and must then call `invalidate_density_cache()`. Assigned arrays are used as they are, without copy, shape or dtype check: after `drift` an array of `float32` stayed `float32` while `deposit_to_grid` returned `float64` **[run]**.

**Memory.** The two particle arrays occupy $16N\,\mathrm{dim}$ bytes. The cached density grid occupies $8N_g^{\mathrm{dim}}$ bytes. The CIC kernels compute indices and weights on the GPU. Force interpolation allocates an output array and may copy noncontiguous or non-`float64` inputs. Computing forces from a potential also allocates FFT grids.

(nb-cache)=
## Density cache

`deposit_to_grid` returns the cached density until `invalidate_density_cache()` is called. The cache is owned by the particle object and is returned itself, not as a defensive copy: an in-place change of the returned array changes the cache, and the same object is returned on every call while the cache is valid. The cache is invalidated by `drift` (at its start), by `integrate_leapfrog` (at its start and again after the drift, before the second force evaluation) and by every `initialize_*` method including a re-initialization of an existing object; sink accretion calls it for the component it removed particles from. Changing `positions`, `m_particle` or `N` by hand, or replacing the arrays, does not invalidate it: after moving the particles a second call returned the old array, and after `invalidate_density_cache()` a new array that is again the cache object **[run]**, **[test: `test_particle_nbody_baryons.py`]**. `deposit_to_grid` and the force interpolation wrap the coordinates internally and do not modify the stored `positions`.

(nb-reproducibility)=
## Reproducibility and compatibility

- **Statistical.** The sampled distributions follow the formulas above up to sampling noise (checked for Hernquist radii and the disk radius, [examples 3 and 4](nb-example-hernquist)).
- **Fixed seed.** Call `cp.random.seed(s)` before construction to repeat a draw under the same implementation. Changes to the sampler or the order of its random draws can change the initial conditions for an existing seed.
- **CIC deposition.** `deposit_to_grid` is reproducible to rounding, not bit for bit: the deposit kernel uses atomic additions in an order that the GPU decides (identical arrays for 1 to 10 particles in repeated deposits, differences up to $3\times10^{-16}$ relative for $10^5$ particles **[run]**, [example 1](nb-example-deposit)). Anything computed from the density inherits this.
- **Checkpoint.** Restored positions and velocities matched the saved arrays bitwise in the component round trip **[run]**. See [checkpoints](nb-checkpoint).
- **Drift of a positive window.** For a positive `dt` and finite inputs `drift` gives bitwise the same positions and velocities as the revision `d613b14` (random 2000-particle state in a random force field, three windows, with substeps) **[run]**; it differs for `dt` < 0 (substep count, [Numerical scheme](nb-drift)) and by raising errors for invalid input.

(nb-methods)=
## Public methods

| Method | Returns | Content |
|---|---|---|
| `deposit_to_grid()` | CuPy `float64` array `(N_grid,) * dim` | cloud-in-cell density in mass per volume ([scheme](nb-deposit)); the cache itself, not a copy |
| `invalidate_density_cache()` | `None` | marks the cached density as outdated |
| `interpolate_force_from_grid(potential_grid)` | `(N, dim)` array | force $-\nabla\Phi$ by FFT, CIC interpolation to the particles ([scheme](nb-force)); the potential must have shape `(N_grid,) * dim` (`ValueError`) |
| `drift(dt, potential_grid, first_step=False, last_step=False)` | `None` | advances positions and velocities by `dt` ([scheme](nb-drift)); `first_step` and `last_step` are accepted and not used |
| `kinetic_energy()` | 0-dimensional CuPy array | $\tfrac12 m_\mathrm{particle}\sum_p\lvert\mathbf v_p\rvert^2$ (the type is a CuPy array, not a Python float **[run]**) |
| `compute_rotation_curve(nbins=40, center=None, zmax=None, rmax=None, axis=None, mass_fraction=0.5)` | four arrays | [rotation curve](nb-rotation) |
| `integrate_leapfrog(force_computer, dt)` | `None` | kick–drift–kick with a user callable `force_computer()` returning `(N, dim)` forces ([scheme](nb-kdk)); nothing in the production evolution calls it |

The remaining methods have underscore names: `_interpolate_force_trilinear(*force_grids)` (accepts one grid per active axis), `_check_force_grids`, `_check_potential_grid` and `_warn_substep_cap` (validation and the warning of `drift`), `_get_default_radius` and `_rotation_velocity` (initial profiles). `SinkNBody` overrides `deposit_to_grid`, `_interpolate_force_trilinear` and `kinetic_energy` and wraps `drift` ([below](nb-sinks)).

(nb-rotation)=
## Rotation curve

`compute_rotation_curve` builds `RotationCurves(simulation)`, takes `rotation.baryon_data(self, center, axis)` and returns the first four values of `RotationCurves.calculate(data, nbins, rmax, zmax, mass_fraction)`: `R_centers`, `vphi_mean`, `vphi_std`, `weights`. `baryon_data` uses the positions, the velocities and `m_particle` for every particle as the weight. The frame (the centre of mass with periodic unwrapping, the bulk velocity subtracted, the axis from the total angular momentum unless `axis` is given) and the binning are those of `RotationCurves` ([Rotation curves](../rotation_curves.md)); particles with non-finite coordinates or velocities are dropped. `Diagnostics.compute_rotation_curves` does not call this method: it calls `baryon_data` and `calculate` itself with `zmax_stars` (default 2.0, while this method has `zmax=None`) and writes the result under `name` to `rotational_velocity.dat` ([Diagnostics](diag-rotation)). Two components with the same `name` get `_<index>` appended there.

(nb-checkpoint)=
## Checkpoint, run configuration and outputs

`checkpointing._save_component` writes `component_<i>_Baryons.npz` with the arrays `positions` and `velocities` and puts `N`, `m_particle`, `name`, `scale_radius` and `truncation_radius` into the manifest of the checkpoint. `_restore_component` creates the object with `Baryons.__new__` (no constructor call, no validation), sets `simulation`, `N`, `m_particle`, `positions`, `velocities`, `name`, `scale_radius` and `truncation_radius` and an empty density cache.

The saved arrays preserve the sampled initial conditions independently of the random seed. See [Simulation restart](sim-restart) and [validation](nb-unverified). Adaptive cosmology can resume from a checkpoint to the original final scale factor. Fixed-step cosmology requires a fresh run. See [Cosmology](../cosmology.md).

`run_config.json` lists every component as `{"type": "Baryons", "name": ..., "count": N}`. The particles enter the outputs as follows: `K_baryons` in `energy.csv`, the deposited density in `baryons_snapshot_at_time_<t>.npy` and in `total_density_snapshot_…`, the rotation curve in `rotational_velocity.dat` and, for a single particle, `particle_trajectory.csv` ([Outputs](ev-output-files)). The trajectory is the wrapped position `positions[0]` at the start of each step and at the end; there is no output of individual velocities.

(nb-sinks)=
## Relation to sinks and gas

`SinkNBody` is a subclass of `NBody` (not of `Baryons`). It calls the `NBody` constructor with `total_mass=1.0` (so it inherits the positive particle-count validation), overrides `drift` (the environment force is smoothed first, then `NBody.drift` runs, with the validation and the substep rule of this page), `_interpolate_force_trilinear`, `deposit_to_grid` and `kinetic_energy` (variable masses), and has its own checkpoint entry; the physics of sinks is on [Sink formation](../sink_formation.md). Sinks read the particles during accretion (`accrete_from_baryons` removes the captured ones and sets `N` and the arrays) and sink formation consumes particles. `Fluid` is not related by inheritance: it stores continuous fields and has its own `drift` ([Gas](gas-class)); gas and particles add their densities to the same total density, and `Evolution_Class` gives the gas `forces_total` and the particles the same or the time-centred force.

```{toctree}
:hidden:

numerics
performance_and_validation
```

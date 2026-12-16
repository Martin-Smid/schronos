(wf-class)=
# Wave function

{py:class}`Wave_function <schronos.Classes.Wave_function_class.Wave_function>` (`schronos/Classes/Wave_function_class.py`) holds one complex field $\psi$ on the simulation grid: the initial state built from a packet
description or a profile file, the later state during the run, and a few numbers that describe a soliton. Users normally do not create it directly: a
{py:class}`Wave_vector_class <schronos.Classes.Wave_vector_class.Wave_vector_class>` ([Wave vector](../wave_vector_class/index.md)) builds one `Wave_function` as a blueprint and derives the $2s+1$ evolved components from it. This reference gives the constructor, the attributes,
the methods, the profile scaling and the soliton formulas.

| Page | Content |
|---|---|
| this page | creation, ownership, constructor, packet types, attributes, methods, what is stored in checkpoints |
| [Soliton profile and formulas](soliton.md) | the profile file, the rescaling to `desired_soliton_mass`, the mass and radius formulas |
| [Performance and validation](performance_and_validation.md) | cost, a runnable checked example, tests, what is not verified |

See also: [Wave packet](wp-class) (the helper that builds the initial `psi`), [Wave vector](wv-class) (the usual creator), [Simulation](sim-add-wave-vector) (`add_wave_vector`, `initialize_simulation`), [Time evolution](ev-class) (who reads `psi` and calls `drift`), [Propagators](prop-kinetic) (the kinetic propagator that `drift` multiplies with), [Scribe](scr-run-config) (`run_config.json`).

(wf-creation)=
## Creation and ownership

`Wave_function(simulation, ...)` is created by the user or, in the normal case, by `Wave_vector_class.__init__` (`Wave_function(**wave_function_kwargs)`, the blueprint). A vector derives its components with `softcopy_psi`, which makes a new `Wave_function` object without running the constructor; these clones are what
`Simulation_Class.add_wave_vector` stores. `Simulation_Class.initialize_simulation` moves them into `sim.wave_functions` ([Initialization](sim-initialize)), and `sim.evolve` returns the same objects (`sim.combined_psi`). A restart builds the objects again from the checkpoint (`checkpointing._restore_wave`, see [below](wf-persist)).

A `Wave_function` copies its grid, `dx`, `boundaries`, `h`, `total_time`, `num_steps`, `N`, `dim`, `mass` (`simulation.mass_s`) and `h_bar_tilde` from the simulation **at creation**. `Simulation_Class.resume` and `start_new_segment` update `h`, `total_time` and `num_steps` of every object in `sim.wave_functions`
afterwards. The evolution itself reads `wf.psi`, `wf.calculate_density()` and `wf.drift(...)`; it does not read the copied numbers.

(wf-constructor)=
## Constructor

`Wave_function(simulation, packet_type="gaussian", momenta=None, means=None, st_deviations=None, potential=None, gravity_potential=None, mass=1, omega=1, desired_soliton_mass=1e6, **kwargs)`

| Argument | Type, shape | Meaning |
|---|---|---|
| `simulation` | `Simulation_Class` | provides `dim`, `N`, `grids`, `dx`, `boundaries`, `h`, `total_time`, `num_steps`, `mass_s`, `h_bar_tilde`, `G`, `dV`, `use_units` |
| `packet_type` | `str` or path-like | `"gaussian"`, `"blank"` or the path of a profile file (see [packet types](wf-packets)); `"LHO"` (a unit-normalized Gaussian of the harmonic-oscillator ground-state form; it adds no potential, see [Wave packet](wp-types)) |
| `momenta` | list of `dim` numbers | momentum of the Gaussian packet per axis, in the simulation units of $\tilde\hbar\cdot k$ (the packet gets the phase $e^{\,i\,\mathbf p\cdot\mathbf x/\tilde\hbar}$). A list whose length is not `dim` raises `InitWaveParamsError` with the tag `"momenta"` (checked when the packet creator is constructed, after `means` and `st_deviations`, so a wrong `means` or `st_deviations` is reported first; non-finite `momenta` or `means` also raise `InitWaveParamsError`) **[test: `test_wave_function_fixes.py`]**. `None` gives `[0]` |
| `means` | list of `dim` numbers | centre of the packet or profile, length units of the run (kpc with the default units). A list of another length raises `InitWaveParamsError` **[run]** |
| `st_deviations` | list of `dim` numbers | standard deviation $\sigma_d$ of the Gaussian amplitude $e^{-(x_d-\mu_d)^2/2\sigma_d^2}$ per axis (the density has $\sigma_d/\sqrt2$); validated (length `dim`) for every packet type; used by `"gaussian"` (every entry must be finite and positive, else `InitWaveParamsError` with the tag `"st_deviations"`) and by `"LHO"` ([Wave packet](wp-types)) |
| `omega` | number | oscillator frequency, used only by `"LHO"` |
| `desired_soliton_mass` | number | target mass of a profile read from a file, in the mass unit of the run ($M_\odot$ by default). Stored for every packet type; used only when `packet_type` points to an existing file **and** `simulation.use_units` is true |
| `potential`, `gravity_potential`, `mass`, `**kwargs` | | accepted and not used: `potential` and `gravity_potential` are not read, `mass` is replaced by `simulation.mass_s` **[run]** (`wf.mass` equals `sim.mass_s` for `mass=77`), the extra keywords are ignored |

The defaults are `None`, replaced by `[0]` (`momenta`, `means`) and `[0.1]` (`st_deviations`), which have length 1: they pass validation only for `dim == 1`, so in 2D and 3D all three lists (`momenta`, `means`, `st_deviations`) must be given (`InitWaveParamsError` otherwise) **[test: `test_wave_function_fixes.py`]**. The list that was passed is stored as the attribute (`wf.means` is that list object); the defaults are new lists for every object.

`multiplicity` is not an argument; it is 1 after construction. `softcopy_psi(new_psi, multiplicity)` is the only place that sets another value.

(wf-packets)=
## Packet types and the initial $\psi$

The constructor calls `Packet.create_psi_0()` (`schronos/Classes/Wave_Packet_Class.py`, the class `Packet`, created with the grids of the simulation) and keeps the result as `wf.psi`: a **NumPy `complex128` array of shape `(N,) * dim`** on the host. It is moved to the GPU (`cp.asarray`)
by `Simulation_Class.check_time_step_restriction` (when gravity is on) or by `Evolution_Class.evolve`, whichever comes first **[run]**; after that `wf.psi` is a CuPy array and `calculate_density()` works (with a NumPy `psi` it raises `TypeError` **[run]**).

| `packet_type` | $\psi$ on the grid | Momentum |
|---|---|---|
| `"gaussian"` | $\psi(\mathbf x)=\prod_d \dfrac{e^{-(x_d-\mu_d)^2/2\sigma_d^2}}{\sqrt{2\pi}\,\sigma_d}$ (a product of one-dimensional Gaussians, **not** normalized to unit mass: $\int\lvert\psi\rvert^2 dV=(2\sqrt\pi\,\sigma)^{-3}$ for equal $\sigma$ in 3D) | multiplied by $e^{\,i\sum_d p_d x_d/\tilde\hbar}$ inside `create_psi_0` |
| file path | the radial profile of the file, linearly interpolated at $r=\lvert\mathbf x-\boldsymbol\mu\rvert$, zero beyond the last tabulated $r$ ([profile format](wf-profile-file)); rescaled afterwards ([Soliton](wf-rescale)) | not applied by `Wave_function`; `Wave_vector_class` multiplies the components by the factor `packet_creator.momentum_propagator` |
| `"LHO"` | harmonic-oscillator ground-state form normalized to unit mass on the grid | applied by `Wave_vector_class` |
| `"blank"` | zeros | not applied by `Wave_function`; `Wave_vector_class` multiplies the (zero) components by the factor |

`desired_soliton_mass` has no effect on `"gaussian"` and `"blank"`. $r$ is the Euclidean distance on the coordinate grids, with no periodic images: a profile centred near the box edge is cut at the edge and the mass on the grid falls below the requested one (mean $x=9.0$ in a box of half-length 9.6, N = 32: 67 % of the requested mass on the grid, and the opposite face has density 0 **[run]**).

The momentum factor $e^{\,i\,\mathbf p\cdot\mathbf x/\tilde\hbar}$ is computed in double precision (a `complex128` array, `Packet.compute_momentum_propagator`, [Wave packet](wp-momentum)); the wavenumber $p/\tilde\hbar$ is not periodic in the box unless $p\,L/\tilde\hbar$ is a multiple of $2\pi$, and the code does not check it.

(wf-attributes)=
## Attributes

| Attribute | Content |
|---|---|
| `psi` | the field, shape `(N,) * dim`; NumPy before the run, CuPy during and after it (see above) |
| `multiplicity` | amplitude factor used by `calculate_density` (1; `softcopy_psi` can set another value) |
| `simulation`, `dim`, `N`, `boundaries`, `dx`, `grids`, `h`, `total_time`, `num_steps` | copied from the simulation at creation; `grids` are the CuPy coordinate arrays of the simulation (shared, not copied) |
| `mass`, `h_bar_tilde` | `simulation.mass_s`, `simulation.h_bar_tilde` at creation |
| `means`, `momenta`, `st_deviations`, `omega`, `packet_type`, `packet_creator` | the constructor arguments and the `Packet` object (`packet_creator` is `None` after a restart) |
| `desired_soliton_mass` | the constructor argument, stored for every packet type |
| `soliton_mass`, `scaling_lambda` | set when an existing profile file is rescaled with `use_units=True` ([Soliton](wf-rescale)) |
| `soliton_radius`, `soliton_mass_radius`, `soliton_dynamic_mass` | set by the constructor for every packet type ([Soliton](wf-soliton-numbers)); `soliton_radius` is `None` if the half-density criterion is never met, `soliton_mass_radius` is `None` for a zero or non-finite mass (`"blank"`); the checkpoint stores `None` as `null` |

(wf-methods)=
## Methods

| Method | Output | Called |
|---|---|---|
| `calculate_density()` | `cp.abs(multiplicity * psi).astype(float64) ** 2`: CuPy `float64`, shape `(N,) * dim`, density $m^2\lvert\psi\rvert^2$ with the multiplicity $m$ | `Evolution_Class._compute_total_density`, once per wave function per call |
| `drift(kinetic_propagator)` | `psi = ifftn(fftn(psi) * kinetic_propagator)`: **one forward and one inverse complex FFT** **[run]**, a new array is assigned to `psi`; returns `None` | `Evolution_Class._drift_all_wave_functions` (see [Time evolution](ev-loop)) |
| `softcopy_psi(new_psi, multiplicity=1)` | a new `Wave_function` created with `__new__`: it shares the attribute objects of the original (grids, `means`, `st_deviations`, `packet_creator`, ...: references, not copies) and takes `new_psi` **without copying it**. The soliton numbers (`soliton_radius`, `soliton_mass_radius`, `soliton_dynamic_mass`, `soliton_mass`, `scaling_lambda`) are copied from the original, not recomputed for `new_psi`: on a component they describe the blueprint (for the default polarization path of `Wave_vector_class` the mass of a component is $a_m^2$ times that of the blueprint, up to rounding, while `soliton_dynamic_mass` keeps the blueprint value; for `independent_fields` there is no such relation) | `Wave_vector_class` (every component) |
| `calculate_soliton_mass()` (alias `calclulate_soliton_mass`) | $\sum\lvert\psi\rvert^2\,dV$ on the grid, without the `multiplicity` (`calculate_density` includes it as $m^2$) | not called by the library |
| `calculate_soliton_mass_from_spherical_data()` | the mass of the profile file, formula in [Soliton](wf-rescale); a `UserWarning` for `dim != 3` (the formula is a 3D spherical integral, so `desired_soliton_mass` is not reached on the grid) | the constructor |
| `calculate_soliton_radius()`, `calculate_soliton_mass_radius(mass_fraction=0.5)`, `calculate_dynamic_core_mass()` | formulas in [Soliton](wf-soliton-numbers) | the constructor |
| `_rescale_psi_to_new_scale_based_on_mass()` | a new `psi` array from the rescaled profile | the constructor |

The three soliton-number methods work with a NumPy and with a CuPy `psi` (they copy it to the host first) **[test: `test_wave_function_fixes.py`]**.

The constructor prints nothing **[test: `test_wave_function_fixes.py`]**. It computes the three soliton numbers from one sort of the cells (`_soliton_diagnostics`); the public methods can still be called on their own. `calculate_soliton_mass_radius(mass_fraction)` accepts $0<\mathtt{mass\_fraction}\le1$ (otherwise `ValueError`) and returns `None` when the mass of the box is zero or not finite, e.g. `packet_type="blank"` (then `soliton_mass_radius` is `None`).

A profile file with `use_units=True` that cannot be scaled raises `SolitonScalingError` (`schronos/Errors/Errors.py`): `desired_soliton_mass` not finite or not positive, a profile mass not finite or not positive, or a `psi` that is not finite after the scaling **[test: `test_wave_function_fixes.py`]**. Other errors (e.g. reading the file) propagate unchanged.

(wf-persist)=
## What is stored

**Snapshots.** `Scribe` writes `wf_<i>_snapshot_at_time_<t>.npy` with `psi` of component `i` (see [Scribe files](scr-formats)).

**Checkpoint** (`checkpointing._wave_metadata`): per wave function the file name or the reference to the snapshot that holds the same `psi`, and `multiplicity`, `means`, `momenta`, `st_deviations`, `omega`, `packet_type`, and, if the attribute exists, `desired_soliton_mass`, `soliton_mass`, `scaling_lambda`, `soliton_radius`, `soliton_mass_radius`, `soliton_dynamic_mass`, `conversion_factor` (never set by the current class; only an old checkpoint can hold it). `_restore_wave` builds `Wave_function.__new__(Wave_function)`, copies the grid and units from the restored simulation, sets `packet_creator = None`, loads `psi` as a CuPy array and sets the stored attributes. A
missing or null `st_deviations` is restored as `[1.0] * dim`. New checkpoints store the component values copied by `softcopy_psi`.

**`run_config.json`** (`Scribe.save_run_config`, key `wave_functions`): one entry per object in `sim.wave_functions` with `packet_type`, `means`, `momenta`, `st_deviations`, `omega`, `multiplicity`, `desired_soliton_mass` (missing attributes are `null`), next to the list `random_seeds.wave_vectors` (`sim.wave_vector_seeds`, see [Wave vector](wv-seeds)) **[run]**. `psi` itself is not in it.

```{toctree}
:hidden:

soliton
performance_and_validation
```

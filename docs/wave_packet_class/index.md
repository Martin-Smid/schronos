(wp-class)=
# Wave packet

{py:class}`Packet <schronos.Classes.Wave_Packet_Class.Packet>` (`schronos/Classes/Wave_Packet_Class.py`) builds the initial field $\psi_0$ on the simulation grid from a packet description or a profile file, and the momentum factor that
`Wave_vector_class` applies to the components. It is a helper of {py:class}`Wave_function <schronos.Classes.Wave_function_class.Wave_function>` ([Wave function](../wave_function_class/index.md)): every `Wave_function` creates one `Packet` and keeps it as `packet_creator`. Users do not create it directly. It is a stand-alone class (it does not inherit from `Wave_function`).

**[run]** marks a measurement from the example or a separate check. **[test: `name`]** refers to coverage in a repository test.

| Page | Content |
|---|---|
| this page | creation, constructor, packet types and formulas, the momentum factor, methods, input checks |
| [Performance and validation](performance_and_validation.md) | a runnable checked example, tests, what is not verified |

See also: [Wave function](wf-class) (creator; [profile file and rescaling](wf-rescale)), [Wave vector](wv-components) (uses `momentum_propagator`), [Simulation](sim-constructor) (grids, units).

(wp-creation)=
## Creation and ownership

`Wave_function.__init__` calls `Packet(packet_type=..., momenta=..., means=..., st_deviations=..., grids=..., dx=..., h_bar_tilde=..., mass=..., omega=..., dim=...)` with the values of the simulation and then `create_psi_0()`; the result becomes `wf.psi`. The `Packet` object stays as `wf.packet_creator` (it is `None` after a restart from a checkpoint). A `Packet` is a configuration object: `means`, `st_deviations` and `momenta` are read in the constructor (the momentum factor is computed there once), and changing them afterwards is not supported. Later uses of it:

| User | What it reads |
|---|---|
| `Wave_function.calculate_soliton_mass_from_spherical_data`, `_rescale_psi_to_new_scale_based_on_mass` | `read_ground_state_data(packet_type)` (the profile table) |
| `Wave_vector_class` (default path, any `packet_type` other than `"gaussian"`; `independent_fields` for every type) | `momentum_propagator` |

(wp-constructor)=
## Constructor

`Packet(packet_type="gaussian", h_bar_tilde=1, dim=1, boundaries=None, potential=None, means=None, st_deviations=None, grids=None, dx=None, mass=1, omega=1, momenta=None, *args, **kwargs)`

| Argument | Meaning |
|---|---|
| `packet_type` | `"gaussian"`, `"blank"`, `"LHO"`, or the path of a profile file ([types](wp-types)) |
| `dim` | number of dimensions |
| `grids` | list of `dim` coordinate arrays (CuPy, shape `(N,) * dim`); required: `None` or a list of another length raises `ValueError` ("Grids must be provided for each dimension.") **[test: `test_wave_packet_fixes`]** |
| `dx` | list of `dim` cell sizes, used by the LHO normalization (one finite positive entry per dimension there) |
| `h_bar_tilde` | $\tilde\hbar$ of the simulation, divides the momenta; finite and positive |
| `means`, `st_deviations` | Per-axis lists or NumPy arrays. For direct `Packet` construction, `None` gives `[0] * dim` and `[0.1] * dim`. `Wave_function` supplies its own defaults, so pass one entry per axis when `dim > 1`. An empty list fails the length check. `means` must be finite. The Gaussian amplitude width is $\sigma$. Its density has width $\sigma/\sqrt2$ (Gaussian and LHO). |
| `momenta` | per-axis momenta, finite; `None` gives a new `[0] * dim`. A length other than `dim` raises `InitWaveParamsError` (tag `momenta`) **[test: `test_wave_packet_fixes`]** |
| `omega` | oscillator frequency in the inverse time unit of the run; used by `"LHO"` only when a standard deviation is not positive (then finite and positive) |
| `boundaries`, `potential`, `mass`, `*args`, `**kwargs` | accepted; `potential` is stored as an attribute that nothing reads, the others are not stored |

The constructor checks `grids`, then the lengths of `means`, `st_deviations` and `momenta` (in this order, `InitWaveParamsError`; `create_psi_0()` repeats the length check as a safeguard), then that `momenta` and `means` are finite and `h_bar_tilde` is finite and positive (`InitWaveParamsError`, tags `momenta`, `means`, `h_bar_tilde`), and then computes `momentum_propagator` ([below](wp-momentum)). Attributes: `dim`, `momenta`, `packet_type`, `means`, `st_deviations`, `grids`, `potential`, `dx`, `h_bar_tilde`, `omega`, `momentum_propagator`.

(wp-types)=
## Packet types and formulas

`create_psi_0()` first repeats the length check of `means`, `st_deviations` and `momenta` (`InitWaveParamsError`, tag `means`, `st_deviations` or `momenta`), then decides:

1. A path-like value, an existing file, or a string ending in `.txt`, `.dat`, `.csv` or `.npy` selects a profile. `create_psi_0()` first tries the supplied path, then looks up missing `schronos/solitons/<file>` paths among the packaged profiles. If neither exists, it raises `FileNotFoundError` **[test: `test_wave_packet_fixes`]**. Every profile uses the same [text format](wf-profile-file).
2. otherwise `"blank"`, `"gaussian"` or `"LHO"`; any other string raises `IncorrectPacketTypeError` **[test: `test_wave_packet_fixes`]**. For `"gaussian"` every `st_deviations` entry must be finite and positive.

| Type | Result | Array | Momentum factor applied |
|---|---|---|---|
| `"gaussian"` | $\psi_0(\mathbf x)=\prod_d \dfrac{e^{-(x_d-\mu_d)^2/2\sigma_d^2}}{\sqrt{2\pi}\,\sigma_d}\;e^{\,i\sum_d p_dx_d/\tilde\hbar}$; not normalized to unit mass: $\int\lvert\psi_0\rvert^2dV=\prod_d(2\sqrt\pi\,\sigma_d)^{-1}$ over the infinite space (on the finite box this holds only if the packet fits into it) | NumPy `complex128` | yes (inside `create_psi_0`) |
| `"blank"` | zeros | NumPy `complex128` | no |
| `"LHO"` | a unit-normalized Gaussian of the harmonic-oscillator ground-state form, $\psi_0=C\prod_d e^{-(x_d-\mu_d)^2/2\sigma_d^2}$ with $C$ chosen so that the discrete sum $\mathrm dV\sum_i\lvert\psi_{0,i}\rvert^2=1$; $\sigma_d$ is `st_deviations` if positive, else $\sqrt{\tilde\hbar/\omega}$. The centre and the width are set independently, so displaced (coherent) and squeezed initial states are possible. The packet type does not add a harmonic potential to the simulation (use `static_potential`) | NumPy `complex128` | no |
| file | the radial profile $\phi(r)$ of the file, linearly interpolated at $r=\lvert\mathbf x-\boldsymbol\mu\rvert$ (`scipy.interpolate.interp1d`, zero outside the tabulated interval); the result has no factor $\tilde\hbar/\sqrt G$ (`Wave_function` applies it in the rescaling) | NumPy `complex128` | no |

The Gaussian and the LHO packet have the same shape for equal $\sigma$ (the ratio of their moduli is constant to $7\times10^{-16}$, N = 32 **[run]**) and differ in the normalization (the Gaussian has mass $0.0224$ for $\sigma=1$ in 3D, the LHO mass 1). With `st_deviations` equal to 0 in the LHO the oscillator frequency decides the width and the mass is 1 **[test: `test_wave_packet_fixes`]**. `Wave_vector_class(packet_type="LHO", ...)` is constructed (its components get the momentum factor, as for a profile file, [Wave vector](wv-components)) and `sim.evolution.evolve` runs 3 steps with it (N = 16) **[test: `test_wave_packet_fixes`]**.
`means` are coordinates of the box (length units of the run). For the Gaussian and the file the distance has no periodic images ([Wave function](wf-packets)). The momenta enter the Gaussian through the absolute coordinate $x_d$, so the phase at the packet centre is $\mathbf p\cdot\boldsymbol\mu/\tilde\hbar$ (checked for $\mu=3$, $p=0.3$ **[run]**).

(wp-momentum)=
## Momentum factor

$$
f(\mathbf x)=\exp\!\Big(i\sum_d \frac{p_d}{\tilde\hbar}\,x_d\Big),
$$

computed in `compute_momentum_propagator` in the constructor, for every packet type, and stored as `momentum_propagator`: a **`complex128`** array of shape `(N,) * dim`. The grids are converted to `float64` first and the real phase is accumulated over the axes in one array (N = 32, box $L=19.2$, $p=0.2,\ 5,\ 50$ with phases up to 61 rad: $\max\big\lvert\lvert f\rvert-1\big\rvert\le2.2\times10^{-16}$ **[run]**, **[test: `test_packet_profile_and_inputs`]** against the closed form to $10^{-14}$, also for grids passed as `float32`). For all-zero momenta it is `np.ones` without touching the grids.

For zero momenta $f=1$ exactly (checked by `tests/spin/test_spin_independent_fields.py`). $p_d/\tilde\hbar$ is the wavenumber of axis $d$; the factor is periodic in the box only if $p_d\,L_d/\tilde\hbar$ is a multiple of $2\pi$ for every axis $d$, which is not checked.

(wp-methods)=
## Methods

| Method | Content |
|---|---|
| `create_psi_0()` | the initial field, see the table above |
| `compute_momentum_propagator()` | the real-space plane-wave phase factor $f$ |
| `return_blank()` | `np.zeros(grids[0].shape, complex128)` |
| `_create_gaussian_packet()`, `_create_LHO_packet()`, `_create_ground_state(file_path)` | the three constructions; the LHO one calls `lin_harmonic_oscillator(self)` (`schronos/Functions/Schrodinger_eq_functions.py`), the Gaussian one `gaussian_packet` of the same module |
| `read_ground_state_data(file_path)` | Opens the supplied path directly and returns a `float64` array of shape `(rows, 2)`, sorted by $r$ ([file format](wf-profile-file)). |
| `compute_original_soliton_mass(file_path)` | $4\pi\int\phi^2r^2dr$, the 3D spherical integral of the profile whatever `dim` is (trapezoidal rule, no unit factor; $(\pi/2)^{3/2}$ for $\phi=e^{-r^2}$ to $10^{-6}$ **[test: `test_packet_profile_and_inputs`]**); $\tilde\hbar^2/G$ times it equals $M_\mathrm{file}$ of `Wave_function` to $10^{-15}$ ($3.8827653$ and $5.3090068343838\times10^{7}$ for `GroundState(1).dat` **[run]**) |

(wp-validation)=
## Input checks (what happens)

| Input | Result **[test: `test_wave_packet_fixes`, `test_packet_profile_and_inputs`]** |
|---|---|
| `momenta` or `means` with NaN or infinity | `InitWaveParamsError` (tag `momenta`, `means`), in the constructor |
| `h_bar_tilde` zero, negative, NaN or infinite | `InitWaveParamsError` (tag `h_bar_tilde`), in the constructor |
| `"LHO"` with `dx` that has not one finite positive entry per dimension (empty, wrong length, zero, negative, NaN, infinite) | `InitWaveParamsError` (tag `dx`); `"gaussian"` and `"blank"` do not look at `dx` |
| `"LHO"` with a non-positive `st_deviations` entry and `omega` not finite and positive | `InitWaveParamsError` (tag `omega`); `omega` is not checked when all `st_deviations` are positive, nor for the other types |
| `grids` is `None` or has not `dim` entries | `ValueError` ("Grids must be provided for each dimension."), in the constructor |
| `means`, `st_deviations` or `momenta` of a length other than `dim`, or an empty list | `InitWaveParamsError` (tag `means`, `st_deviations`, `momenta`; reported in this order), in the constructor and again in `create_psi_0` |
| `means`, `st_deviations` as NumPy arrays | accepted, same field as the lists |
| `st_deviations` zero, negative, NaN or infinite with `"gaussian"` | `InitWaveParamsError` (tag `st_deviations`); for `"LHO"` NaN or infinite entries raise the same error, while finite zero or negative entries mean "use `omega`"; `"blank"` and the profile file do not check the value |
| unknown `packet_type` string | `IncorrectPacketTypeError` |
| file (`str` with a profile extension, or `pathlib.Path`) that does not exist | `FileNotFoundError` |
| a line of a profile file with a non-numeric value in the first two columns | `ValueError` with the file name and the line number |
| a profile file without a line of three columns (only comments, or two columns) | `ValueError` (message `no data rows with at least 3 columns in '<file>'`) |
| profile rows not in increasing $r$ | accepted: the reader sorts the table by $r$, so the field and both soliton masses equal those of the sorted file |
| tab-separated columns | accepted |
| a profile with fewer than 2 data rows, a NaN or infinite value, a negative $r$, or a repeated $r$ | `ValueError` with the file name (checked after sorting) |
| a negative $\phi$ | accepted |

All files of `schronos/solitons/` (`GroundState(1).dat`, `Modo*.dat`, `ModoBH.dat`) pass these checks **[test: `test_packet_profile_and_inputs`]**.

```{toctree}
:hidden:

performance_and_validation
```

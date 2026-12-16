# Configuration

(sim-constructor)=
## Constructor

```text
Simulation_Class(
    dim, boundaries, N, total_time=None, h=None,
    order_of_evolution=2, m_s=2.5e-22,
    sponge_V0=0.6, use_sponge=False, use_gravity=True,
    static_potential=None, baryonic_model=None, save_max_vals=False,
    sink_formation=None,
    sim_units={"dUnits": "kpc", "tUnits": "Gyr",
               "mUnits": "Msun", "eUnits": "eV"},
    use_units=True, self_int=False, a_s=None,
    output_root="schronos_output",
    self_int_model=0, self_int_g=0.0, self_int_lambda=0.0, self_int_g5=0.0,
    *, cosmology=None, adaptive=None,
)
```

Missing or wrongly typed arguments raise `MissingArgumentError` or `TypeMismatchError` (`schronos/Errors/Errors.py`).

Fixed-step runs require `total_time` and `h`. Adaptive comoving runs derive the interval from `cosmology` and omit both. See [Run modes](../run_modes.md#comoving-runs) and [Cosmology](../cosmology.md).

### Domain and integration

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dim` | `int` | required | Number of spatial dimensions. Python `int` only (`np.int64` is rejected). |
| `boundaries` | `list` of `dim` pairs | required | One `(min, max)` per axis, numbers, `min < max`, in length units. Must be a `list`. |
| `N` | `int` | required | Grid points per axis. Python `int` only. |
| `total_time` | `int`, `float` or `None` | `None` | Requested duration in time units, required for fixed steps. |
| `h` | `int`, `float` or `None` | `None` | Integration step in time units, required for fixed steps. |
| `order_of_evolution` | `int` | `2` | 2, 4 or 6 (otherwise `ValueError`). **Use 2 with any baryons.** |
| `sim_units` | `dict` | see signature | [Units](sim-units). |
| `use_units` | `bool` | `True` | Physical (`True`) or dimensionless (`False`) constants. |
| `save_max_vals` | `bool` | `False` | Record the maximum total density; see [Output](sim-output). |
| `output_root` | `str` | `"schronos_output"` | Parent folder of the `simulation_<timestamp>` run folders (created if missing). |

**Grid.** Per axis `np.linspace(min, max, N, endpoint=False)`: periodic, `N` points, the upper endpoint excluded, `dx = (max - min) / N`.
A malformed `boundaries` entry (wrong length, non-numeric, `min >= max`) raises `BoundaryFormatError`.

**Fixed steps.** If `total_time / h` is an integer within `1e-10`, `num_steps = round(total_time / h)` (`0.3 / 0.1` gives 3). Otherwise
`num_steps = int(total_time / h)`, the run ends **before** `total_time`, and a `UserWarning` is issued. Always choose `total_time` as
an integer multiple of `h` (`current_time` is `num_steps * h`, see [`evolve()`](sim-evolve)). For choosing `h` see
[Time-step restriction](sim-time-step).

Use order 2 with baryonic components. Orders 4 and 6 are higher-order wave splitting schemes. For gas and comoving runs, see [Run modes](../run_modes.md).

Set `output_root` before initialization. The constructor setting is recorded in checkpoints and retained by new segments. Recovery output follows the [restart rules](sim-restart).

(sim-units)=
### Units

`sim_units` is a dict with four keys; each value is the **name of an astropy unit**. Supply all four.

| Key | Quantity | Default |
|---|---|---|
| `dUnits` | length | `"kpc"` |
| `tUnits` | time | `"Gyr"` |
| `mUnits` | mass | `"Msun"` |
| `eUnits` | unit of the particle mass `m_s` (energy/c²) | `"eV"` |

The class derives `mass_s` (`m_s` in `mUnits`), `c`, `G`, `h_bar` and `h_bar_tilde = h_bar / mass_s`. With the defaults, density is in
Msun/kpc³ and potential (per unit mass) in kpc²/Gyr².

```{note}
All constants pass through `astropy.units` / `astropy.constants`, so other unit names should work, but **only the default set has been
tested**, and the rest of the code base and these docs assume kpc / Msun / Gyr.
```

**`use_units=False`** sets `h_bar = h_bar_tilde = G = c = mass_s = 1` (end of `setup_units`; the propagator repeats it) and switches off
the soliton mass rescaling of file profiles. Intended for dimensionless tests (Sod shock tube, harmonic oscillator); other setups
probably work but are not verified.

### Physics

| Parameter | Type | Default | Description |
|---|---|---|---|
| `use_gravity` | `bool` | `True` | Self-consistent gravitational potential (Poisson solver). |
| `static_potential` | callable `f(sim)` or `None` | `None` | Extra time-independent potential per unit mass; [details](sim-static-potential). |
| `m_s` | number | `2.5e-22` | ULDM particle mass in `eUnits`/c². NumPy scalars accepted, stored as `float`. |
| `use_sponge` | `bool` | `False` | Absorbing layer at the box edge; [details](sim-sponge). |
| `sponge_V0` | number | `0.6` | Sponge strength, stored as `float`. |
| `self_int_model` | `int` or `str` | `0` | Self-interaction model: `0`/`'none'` (default), `1`/`'kerr'`, `2`/`'ispin'`, `3`/`'cubic_quintic'`; [details](sim-self-int), [table](self-interaction-models). |
| `self_int_g` | number | `0.0` | Coupling $g$ of models 1 and 3 in code units (`self_int_g_from_scattering_length(a_s)` converts a scattering length). |
| `self_int_lambda` | number | `0.0` | Dimensionless $\lambda$ of model 2 (arXiv:2211.08433, eq. 2.4). |
| `self_int_g5` | number | `0.0` | Quintic coupling $g_5$ of model 3. |
| `self_int` | `bool` | `False` | **Deprecated**: `True` selects model 2 and needs `self_int_lambda` (`DeprecationWarning`). |
| `a_s` | number or `None` | `None` | If supplied, raises `ValueError` with `self_int=True`. Otherwise ignored with a `DeprecationWarning`. |
| `sink_formation` | `dict` or `None` | `None` | Automatic sink formation; [details](sim-sink-formation). |
| `baryonic_model` | `str` or `None` | `None` | Legacy shortcut; [details](sim-baryonic-model). |

**`use_gravity=False`** makes the gravitational potential identically zero. The static potential stays active. The analytic sink potential is zero too (**[test: `tests/sink/test_sink_gravity_off.py`]**), and so are the
sink-sink pair forces of `SinkNBody` and the sink terms of `W`; sinks and particles feel only the static potential.

(sim-switches)=
## Additional switches

Plain attributes, not constructor arguments. Set them on the instance **before** `evolve()`. They are stored in checkpoints and
`run_config.json` (`simulation_config["class_switches"]`) and restored by `from_checkpoint`; a checkpoint without the key gives the class
defaults.

| Attribute | Default | Effect |
|---|---|---|
| `sim.sink_accretion` | `False` | Sinks accrete gas and particles (Bondi; `SinkNBody.bondi_local`) before every step. |
| `sim.sink_accretion_uldm` | `False` | Together with `sink_accretion`: sinks also absorb ψ; see [ULDM accretion](sim-sink-accretion). |
| `sim.sink_merging` | `False` | Merge gravitationally bound sinks closer than the merge radius, every step. |
| `sim.sink_merge_radius` | `None` | Merge radius in length units; `None` = capture radius. |
| `sim.baryon_time_centered_force` | `True` | Particles and sinks feel the force averaged over the step (order 2 only); `False`: frozen force, cheaper. |
| `sim.poisson_boundary` | `"periodic"` | Select `"isolated"` for free-space gravity on a grid with equal spacing in every direction. Isolated gravity does not support sinks or comoving runs. |
| `sim.strict_time_step` | `True` | `True`: a step above the stability limit raises `ValueError`; `False`: warning only. |

**Time-centred force.** Second order in `h` for a time-varying source, at the cost of an extra drift, density deposit and Poisson solve,
about **1.7×** per step. It is on by default; with the switch off (`sim.baryon_time_centered_force = False`) the force is frozen at the
start of the step (first order in `h`, cheaper). Gas, and orders 4 and 6, are not affected.

## Numerical considerations

### Grid memory

The coordinate grids alone take `dim · N^dim · 8` bytes of GPU memory (float64), allocated in the **constructor**. Fourier grids, wave
functions, propagators, the `complex64` sponge and temporaries come on top. Example: `dim = 3`, `N = 256` → 0.4 GB for the coordinates
alone.

(sim-time-step)=
### Time-step restriction

For runs with wave functions, initialization checks

$$
h_{\max}=\frac12\min\left(
\frac{4\,\Delta x_{\min}^2}{3\pi\tilde{\hbar}},\;
\frac{2\pi\tilde{\hbar}}{V_{\max}}
\right),
\qquad \tilde\hbar=\hbar/m_s,
$$

Here $V_{\max}$ is the largest of the initial potential bounds considered by the code. These include the static field alone, the sum of grid gravity and the static field, the self-interaction bound when enabled and a floor of `1e-10`.

- φ_gravity is the potential of the **initial state** (ψ and baryons), solved when the evolution engine is built, so the check runs after
  the propagator and evolution exist. The analytic sink potential is left out (its softened peak would dominate).
- With `use_gravity=False`, or before `initialize_simulation()`, the grid-gravity contribution is skipped.
- `h > h_max` raises `ValueError` (`strict_time_step = True`) or prints a warning (`False`).
- **Skipped** (one line printed) when there are no wave functions: gas has its own CFL substeps, particle steps are not checked.

```{warning}
This criterion samples the initial state. The runtime sink-potential warning covers a separate check. See
[Choose the grid and time step](../user_guide.md#choose-the-grid-and-time-step).
```

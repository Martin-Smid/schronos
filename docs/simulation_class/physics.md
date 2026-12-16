# Physical models

Options of the constructor that switch on or modify physics. Parameter tables are in [Configuration](configuration.md).

(sim-static-potential)=
## Static potential

A callable that receives **the simulation** and returns a **CuPy** array of shape `(N,) * dim`, the potential **per unit mass** (same
quantity as the gravitational φ, kpc²/Gyr² in default units):

```python
from schronos import Simulation_Class

omega = 1.0  # inverse time units

def harmonic(sim):
    return 0.5 * omega**2 * sum(g**2 for g in sim.grids)   # sim.grids are CuPy arrays

sim = Simulation_Class(
    dim=1, boundaries=[(-5.0, 5.0)], N=64,
    total_time=0.01, h=0.001, static_potential=harmonic,
)
```

What the code does with it:

- **ψ:** multiplied by `exp(-i h V / h_bar_tilde)` in the kick. The static propagators are built once when the evolution engine is
  created.
- **Particles, sinks and gas** feel its **real part**: it is evaluated once and added to the environment potential from which all
  baryon forces are computed, also with `use_gravity=False`. ψ gets it only through the static propagator, so it is not counted twice.
  In the test a particle, a sink and gas oscillate in a periodic harmonic well, and `K + W` including `W_static` is conserved to a few
  per cent (limited by the cell-smoothed `W_static` of a CIC-deposited particle).
- Initialization can evaluate the callable several times when building propagators and checking the time step. Energy diagnostics normally reuse the cached field for `W_static`.

```{warning}
Keep the function cheap, deterministic, time independent and free of side effects: it is called repeatedly.
```

- The evaluated field is stored once per run as `<run folder>/static_potential.npy`; see [Checkpoints](sim-checkpoints).

**Sign.** V is added to φ (φ < 0 for attraction), so an **attractive potential is negative**, e.g. a point mass V = −GM/r. Example:
`gravity_potential(simulation, mass_multiplier=1, center=None)` in `schronos/Functions/Schrodinger_eq_functions.py` (regularised at
r = 0 by the cell size; mass hard-coded to 10⁶ Msun × `mass_multiplier`; centre defaults to the origin; set the arguments with
`functools.partial` or a lambda).

(sim-sponge)=
## Sponge boundary

An imaginary potential near the box edge that absorbs outgoing waves which would otherwise re-enter through the periodic boundary. It
does not change the periodic boundary condition itself. Spherical around the box centre, using the **largest** box half-length, so in a
non-cubic box the faces are not covered equally. Stored as `complex64`. It acts on **ψ only**; baryons do not feel it.

`use_sponge` and `sponge_V0` are properties: assigning them on an existing object rebuilds `sim.sponge_potential`, which the propagator
reads live (`start_new_segment(use_sponge=...)` works too).

```{warning}
**Experimental.** the sponge removes mass and energy from the field.
```

### Profile

Phys. Rev. D 94, 043513, 2016; `sponge_V0 = 0.6` is the value from that paper:

$$
V_s(r)=-\frac{iV_0}{2}\left[2+\tanh\!\left(\frac{r-r_s}{\delta}\right)-\tanh\!\left(\frac{r_s}{\delta}\right)\right]\Theta(r-r_p),
$$

with r_N the largest box half-length, r_p = 7r_N/8, r_s = (r_N + r_p)/2, δ = r_N − r_p, r the distance from the box centre; the code
uses a strict `r > rp` mask.

(sim-sponge-energy)=
### Energy accounting

The kick multiplies ψ by `exp(dt · Im(V_s) / h_bar_tilde)`. After every kick the energy lost is booked: `E(ψ / factor) − E(ψ)` is
added to `sim.E_diss_sponge_total` (K by one FFT pair, W from the density change with one Poisson solve; with sinks present the full
energy is evaluated twice). ψ itself is unchanged: bitwise equal to a run without the bookkeeping (checked).

`energy.csv` reports

```
E_tot_cons = K_total + W + U_iso + E_diss
```

where `E_diss` sums energy dissipated by sinks (kinetic, formation, merging, absorbed from ψ) and the sponge. It is a bookkeeping
diagnostic, not a guarantee of exact conservation. The deviation converges with `h`. The overhead depends on grid size and the other components. See [FFT counts](ev-cost). For a damping factor $d$, the booked loss is the energy of $\psi_+/d$ minus that of $\psi_+$, evaluated at the final phases. It includes the change in wave self-interaction energy. A single kick can give a negative loss because spatial damping can create gradients. See `tests/other/test_sponge_energy.py` and `tests/other/test_sponge_nonlinear.py`.

(sim-self-int)=
## Self-interaction

`self_int_model` selects the model (0 none, 1 Kerr $g\lvert\psi\rvert^2$, 2 i-SPin of arXiv:2211.08433, 3 cubic-quintic); the numbering table, the units of $g$, the
energy term and the deprecated `self_int` / `a_s` are in [Self-interaction](../self_interaction.md). Off by default. The relation of the couplings to $f_a$ or to a
physical scattering length is not validated against a publication.

(sim-sink-formation)=
## Sink formation and accretion

`sink_formation` is `None` (no automatic formation) or a configuration dict. One criterion is applied to particles, gas and ULDM together:
a sink forms in a cell that stays above a density threshold, and it consumes the particles and gas around it. Full reference:
**[Sink formation](../sink_formation.md)**. Most used keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `"both"` | `"baryons"`, `"gas"` or `"both"`: what counts in the density and is consumed |
| `density_threshold` | `None` | Density [Msun/kpc³] above which a sink forms; overrides automatic values |
| `include_uldm` | `False` | Add the ULDM density to the compared density (and to the density from which the gas excess is consumed) |
| `federrath_checks` | `False` | Require a converging, bound region |
| `dynamic_threshold` | `False` | Recompute the Truelove threshold at every check |
| `consecutive_steps` | `1` | Threshold must hold for this many checks |
| `check_interval` | `10` | Check every this many steps |
| `gas_r_acc_cells` | `2` | Accretion radius in cells |

```python
sim.enable_sink_particle_formation(
    source="baryons", density_threshold=1e5,
    consecutive_steps=5, check_interval=10,
)
```

- **Validation.** Unknown keys raise `ValueError` with the closest valid key, in the constructor, `enable_sink_particle_formation` and
  `start_new_segment`. Valid keys: the parameters of `Evolution_Class.enable_sink_particle_formation` plus `baryon_sigma_floor`,
  `baryon_NJ`, `gas_NJ`, `gas_cs_floor`, `gas_cs_truelove`, `gas_mode`, `merge_r_cells`, `merge_interval`.
- **Automatic thresholds** are resolved in `initialize_simulation` from the gas sound speed or the particle velocity dispersion, so add
  those components **before** `evolve()`. For particle thresholds from velocity dispersion without an explicit threshold,
  `baryon_sigma_floor` is required. If no threshold can be resolved and `dynamic_threshold` is off, initialization prints a boxed warning
  "sinks will never form" with the reason.
- The dict is copied to `sim._sink_cfg` and the resolved thresholds are **written into it**, so a resolved value stays explicit after
  `from_checkpoint` and `start_new_segment` (it is not recomputed).

(sim-sink-accretion)=
### Accretion

Enable ULDM absorption with both `sink_accretion` and `sink_accretion_uldm`. The default area model uses the black-hole mass. Configure the absorption model and its scale on the sink system. See [Sinks](../sink_nbody_class/index.md) for the model choices and accounting.

(sim-baryonic-model)=
## Legacy `baryonic_model`

If a string is given, `__init__` adds `Baryons(self, N_particles=5000, total_mass=53090, init_profile=baryonic_model)`. Prefer an explicit
`sim.add_baryons(Baryons(...))`. The shortcut itself is not restored by `from_checkpoint`; its particles are.

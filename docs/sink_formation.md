# Sink formation

Use the `sink_formation` dictionary argument of [Simulation_Class](simulation_class/index.md) to seed sinks during a 3D simulation. Add the source components before initializing the simulation so it can resolve any automatic thresholds. You can also call `sim.enable_sink_particle_formation(**cfg)` to update the configuration and apply it immediately if evolution is initialized.

## Configuration keys

| Key | Default | Meaning |
|---|---|---|
| `source` | `"both"` | Selects the matter included in the density calculation and available for consumption. Use `"baryons"` for particles, `"gas"` for gas, or `"both"`. |
| `density_threshold` | `None` | Explicit threshold in solar masses per cubic kiloparsec. It takes precedence over all automatic thresholds. |
| `gas_density_threshold` | `None` | Static fallback when `density_threshold` is unset. With gas present, `source` set to `"gas"` or `"both"`, and `gas_mode="truelove"`, initialization fills an unset value with $\pi c_s^2/[G(N_J\,dx)^2]$. Here $dx$ is the smallest grid spacing. |
| `gas_NJ`, `gas_cs_floor`, `gas_cs_truelove`, `gas_mode` | `4`, `None`, `None`, `"truelove"` | Configure the automatic gas threshold. `gas_cs_truelove` supplies the sound speed in place of `gas.cs`, and `gas_cs_floor` sets its lower bound. |
| `baryon_sigma_floor`, `baryon_NJ` | `None`, `gas_NJ` | When `source` includes particles, particles are present, `dynamic_threshold` is off, and a floor is supplied, initialization fills an unset `density_threshold` with $\pi\max(\sigma,\sigma_{\rm floor})^2/[G(N_J\,dx)^2]$. Here $\sigma$ is the global one-dimensional particle velocity dispersion. |
| `dynamic_threshold` | `False` | With `density_threshold` unset, recompute the Truelove threshold at each check using the maximum of local gas $\gamma P/\rho$, global particle $\sigma^2$, and the squared speed floors. Uses `baryon_NJ` if supplied, otherwise `gas_NJ`. Cells without a usable speed have an infinite threshold. If no positive speed is available anywhere, the check uses the static fallback. |
| `include_uldm` | `False` | Adds wave density $\sum_i\lvert\psi_i\rvert^2$ to the seed density and the density used to calculate removable gas. This can cause a sink to take gas whose own density is below the threshold. Only particles and gas supply mass at formation. |
| `federrath_checks` | `False` | Requires converging flow and negative total binding energy for the particles and gas in the seed region. The bound check uses kinetic energy relative to the centre of mass, gas thermal energy, and approximate baryonic self-gravity $-3GM_b^2/(5r)$. |
| `federrath_thermal_factor` | `None` | Uses $\sum P\,dV/(\gamma-1)$ for gas thermal energy in the bound check by default. A supplied factor $f$ uses $f\sum P\,dV$ as a pressure-support proxy. |
| `consecutive_steps` | `1` | Number of consecutive formation checks above the threshold required to make a cell eligible. |
| `check_interval` | `10` | Run checks at step indices divisible by this value, beginning at step 0. |
| `gas_r_acc_cells` | `2` | Aggregation radius for particles and gas, in units of the smallest grid spacing. |
| `merge_r_cells`, `merge_interval` | `2`, `10` | After a formation event, merge bound sinks within this radius in cells if the step index is divisible by `merge_interval` and there is more than one sink. |
| `enable_gas_sinks`, `gas_consecutive_steps`, `gas_check_interval` | Legacy keys | Accepted for compatibility. Gas uses the same `source`, `consecutive_steps`, and `check_interval` settings as particles. |

See `examples/dwarf_sandbox.py` for a configuration with ULDM, particles, and gas.

## How a sink forms

1. On each scheduled check with a threshold, `SinkFormationTracker` increments the counter in cells strictly above the threshold and clears counters in cells at or below it. A cell becomes eligible when its counter reaches `consecutive_steps`. A successful seed resets its counter. A skipped seed can qualify again at the next check.
2. Eligible local density peaks are evaluated in descending density order. The neighbourhood uses a physical spherical footprint with periodic wrapping. Existing and newly formed sinks exclude seeds within the aggregation radius. A peak that fails the collapse checks stops suppressing nearby peaks, so eligible neighbours can be evaluated.
3. The seed takes all selected particles within the radius, then removes gas using the remaining density excess above the threshold. Gas removal is capped at the density above the gas floor. The gas velocity is preserved and its energy density scales with the remaining mass. Density is recomputed as material is removed.
4. The sink is placed at the centre of mass of the consumed material and receives its mass, momentum, and angular momentum about the centre of mass. Formation adds lost relative kinetic energy and removed gas thermal energy to `E_diss_formation_total`. New sinks join the simulation's single `SinkNBody` system.

### Checkpoints and restarts

Checkpoints store the resolved formation configuration and the tracker counters. On resume, initialization restores a matching counter grid and continues the formation schedule from the saved simulation step. A checkpoint without a saved counter grid starts with zero counts. Resolved static thresholds carry forward, and a dynamic threshold is calculated again at each check when enabled.

`start_new_segment()` restarts the check schedule at step 0. Initialization builds fresh counters when the simulation has no loaded checkpoint state. If the endpoint was loaded from a checkpoint, initialization restores its saved counters when the grid shape matches.

## Related switches (not part of the dict)

See [Simulation_Class configuration](simulation_class/configuration.md).

- `sim.sink_accretion = True` enables gas and particle accretion before each evolution step. Set `sink.bondi_local = True` on a sink system to use the local sound speed and gas velocity relative to the sink in the Bondi–Hoyle–Lyttleton rate.
- `sim.sink_merging = True` enables per-step merging of bound sinks using `sim.sink_merge_radius`, independently of the formation-time merge settings.
- `sim.sink_accretion_uldm = True` enables wave absorption when `sim.sink_accretion` is also enabled.

## Pitfalls

- A static threshold needs an explicit value or sufficient input for automatic resolution. For particle-only formation, supply `density_threshold` or `baryon_sigma_floor`, or enable `dynamic_threshold`. Initialization warns if no static threshold is available and the dynamic threshold is disabled.
- The constructor, `enable_sink_particle_formation()`, and `start_new_segment()` raise `ValueError` on unknown configuration keys.
- Sink formation requires three spatial dimensions. Choose a radius small enough that the aggregation footprint fits within the periodic grid without overlapping itself.

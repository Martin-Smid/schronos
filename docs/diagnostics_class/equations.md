# Equations

(diag-kinetic)=
## Kinetic part: `K_flow`, `U_quantum`, `K_baryons`

For each wave function, let $f = m\psi$, where $m$ is its `multiplicity` (defaults to 1 if absent), and let $\rho = |f|^2$ from `calculate_density()`.

$$
K_f = \tfrac12\tilde\hbar^2\int|\nabla f|^2\,dV,\qquad
U_\mathrm{quantum} = \tfrac12\tilde\hbar^2\int|\nabla\sqrt{\rho+10^{-30}}|^2\,dV,\qquad
K_\mathrm{flow} = K_f - U_\mathrm{quantum}.
$$

Diagnostics sums these terms across the waves. By Parseval's identity, each spectral gradient integral uses
$\Delta V\sum_{\mathbf{k}} |\mathbf{k}|^2 |\mathrm{FFT}(f)_{\mathbf{k}}|^2 / N_\mathrm{cells}$, with the corresponding amplitude for the quantum term. Here $\Delta V$ is `prod(simulation.dx)`, and $\tilde\hbar$ is read from `simulation.h_bar_tilde`.

$$
K_\mathrm{baryons} = \sum_\mathrm{systems} \mathtt{kinetic\_energy()},\qquad
K_\mathrm{total} = K_\mathrm{flow} + U_\mathrm{quantum} + K_\mathrm{baryons}.
$$

`kinetic_energy()` is $\tfrac12 m_\mathrm{particle}\sum v^2$ for particles (`NBody`), $\tfrac12\sum m_i v_i^2$ for sinks (`SinkNBody`, variable masses) and $\tfrac12\int\rho v^2dV$ for
gas (`Fluid`); every system that has the method is included, sinks and gas as well.


(diag-potential)=
## Potential part: `W_self`, `W_static`, `W`

Let $\rho_w$ be the supplied `total_density` of waves, particles and gas. Its mean-zero potential $\phi_w$ is obtained from the [periodic Poisson solver](prop-poisson) with `use_external=False`, even when the dynamics use an external density. With sinks, $\phi_s$ is their analytic periodic potential and $\rho_s$ is their deposited density. A sink system uses `deposit_to_grid_smoothed()` if `smooth_force` is enabled and `deposit_to_grid()` otherwise. Setting `use_gravity=False` zeroes the gravitational terms.

$$
W_\mathrm{self} = \underbrace{\tfrac12\!\int\!\rho_w\phi_w\,dV}_{W_{ww}}
 + \underbrace{\tfrac12\!\int\!\rho_s\phi_s\,dV}_{W_{ss}}
 + \underbrace{\tfrac12\!\int\!\left(\rho_w\phi_s + \rho_s\phi_w\right)dV}_{W_{ws}},\qquad
W_\mathrm{static} = \int(\rho_w+\rho_s)\,\mathrm{Re}\,\phi_\mathrm{static}\,dV,
$$

$$
W = W_\mathrm{self} + W_\mathrm{static}.
$$

- $W_{ss}$: if a sink system has `smooth_force` (the default) or `Diagnostics.analytic_sink_energy` is `True`, the grid integral is replaced by
  $\sum$ `SinkNBody.potential_energy_analytic()` over the sink systems, the analytic pair sum of Gaussian-extended bodies including the self terms and the periodic mean-density
  correction. `analytic_sink_energy` defaults to `False`. The analytic sum includes pairs within each sink system.
- $W_\mathrm{static}$ carries no factor $\tfrac12$ (the static potential is external). The field is taken from `simulation.evolution.static_potential_field` (evaluated once by Evolution) as long as `simulation.static_potential` is the function Evolution evaluated it from (`evolution._static_potential_source`); otherwise `simulation.static_potential(simulation)` is evaluated at that call. `None` gives 0. Replacing `sim.static_potential` after `initialize_simulation()` is not supported for the dynamics (propagators and baryon forces keep the cached field); the diagnostics follow the new function.
- Without sink systems, $W_{ss}$ and $W_{ws}$ are zero. With `smooth_force` or `analytic_sink_energy`, the analytic sum replaces the grid integral for $W_{ss}$.
- `W_self` and `W` are returned as `cp.real(...)` of the sums.


(diag-dissipation)=
## `U_iso` and `E_diss`

- `U_iso` = $\sum$ `internal_energy()` over the systems whose class name is exactly `Fluid` (`_is_gas_system`, case-insensitive): $\int\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})\,dV$; 0 without gas.
- `E_diss` = `simulation.E_diss_sponge_total` $+$ for every sink system (`_is_sink_system`) `E_diss_kin_total + E_diss_formation_total + E_diss_merge_total + E_diss_uldm_total`.
  They are cumulative totals kept by the producers (`Evolution_Class._book_sponge_energy` for the sponge, the sink class for the others); `Diagnostics` only adds them.
- Then `Scribe.log_energy_detailed` forms $E_\mathrm{total} = K_\mathrm{total} + W + U_\mathrm{iso}$ and $E_\mathrm{tot,cons} = E_\mathrm{total} + E_\mathrm{diss}$.

The ledger records signed energy changes, including ULDM absorption. Gas cooling and energy-floor injection have their own counters. The gravitational changes of gas or particle capture and sink formation are outside the ledger. For sink merges and reservoir draining, the ledger omits changes in interaction with the grid and the static potential. Consequently, `E_tot_cons` can jump at events and drift between them.

When `self_int_model != 0`, `compute_energy` returns the wave self-interaction energy as `U_self` and includes it once in the logged `W`. With interactions disabled `U_self` is zero. `W_self` and `W_static` report the gravitational and static terms above.

(diag-sources)=
## What is taken from where

| Quantity | Wave functions | `total_density` | Sinks | Gas | Other particles |
|---|---|---|---|---|---|
| $K_\mathrm{flow}$, $U_\mathrm{quantum}$ | effective wave function and density amplitude | not used | not used | not used | not used |
| $K_\mathrm{baryons}$ | not used | not used | `kinetic_energy()` | `kinetic_energy()` | `kinetic_energy()` |
| $W_{ww}$ | through $\rho_w$ | $\rho_w$ | excluded | through $\rho_w$ | through $\rho_w$ |
| $W_{ss}$, $W_{ws}$ | through $\rho_w$ | $\rho_w$ | $\rho_s$ (deposit), $\phi_s$ (analytic) | through $\rho_w$ | through $\rho_w$ |
| $W_\mathrm{static}$ | through $\rho_w$ | $\rho_w$ | $\rho_s$ | through $\rho_w$ | through $\rho_w$ |
| $U_\mathrm{iso}$ | no | no | no | `internal_energy()` | no |
| $E_\mathrm{diss}$ | no (the sponge total is a simulation attribute) | no | four totals | no | no |

`total_density` is supplied by the caller. `Evolution_Class._compute_total_density` makes it from the wave functions and the non-sink baryonic systems, which is what the table assumes;
`Diagnostics` does not check it, so a different density given to `compute_energy` changes only the $W$ terms and not the kinetic ones.


(diag-units)=
## Units

All energies are in mass $\times$ (length/time)$^2$ of the simulation units (Msun kpc$^2$/Gyr$^2$ by default). Derived from the definitions: $\psi$ is a density amplitude ($\lvert\psi\rvert^2$ in Msun/kpc$^3$),
$\tilde\hbar$ in kpc$^2$/Gyr, so $\tilde\hbar^2\int\lvert\nabla\psi\rvert^2dV$ has the unit above; $\phi$ is a potential per unit mass (kpc$^2$/Gyr$^2$) and $G$ is `simulation.G` in the same system.


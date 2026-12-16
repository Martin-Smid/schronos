(gas-numerics)=
# Numerical scheme

(gas-equations)=
## Equations

The gas obeys the compressible Euler equations in a periodic box. It evolves mass density $\rho$, momentum density $\rho\mathbf v$ and total energy density $E=\rho e+\tfrac12\rho|\mathbf v|^2$. Pressure is $P=(\gamma-1)\rho e$. Gravity adds $\rho\mathbf g$ to the momentum equation and $\rho\mathbf v\cdot\mathbf g$ to the energy equation, with $\mathbf g=-\nabla\Phi$. Optional cooling removes internal energy. See [Poisson solver and forces](prop-forces).

(gas-numerics-switches)=
## Numerical options

| Keyword | Default | Other choices |
|---|---|---|
| `riemann_solver` | `hllc` uses Einfeldt wave speed estimates and resolves stationary contacts | `rusanov` uses the local Lax–Friedrichs flux |
| `sweep_order` | `alternate` sweeps forward on even hydro substeps and backward on odd ones, starting from count zero | `fixed` always sweeps forward |
| `time_integrator` | `rk2` uses SSP-RK2 (Heun) for each directional sweep | `euler` uses one forward-Euler stage |
| `limiter` | `vanleer` limits slopes of the primitive variables | `minmod` and `mc` (monotonized central) |

Select `rusanov`, `fixed`, `euler` and `minmod` together to reproduce the legacy hydro configuration. The stored reference is checked with a tolerance of $10^{-13}$ times the maximum absolute value of each reference field. Tests cover conservation in smooth periodic flow for all 24 combinations. See `tests/gas/test_gas_numerics_options.py`.

(gas-sweeps)=
## Directional sweeps

Each hydro substep sweeps once along every axis. Each sweep advances the full substep duration using the spacing of that axis. Periodic neighbors are obtained with `cp.roll`.

1. Reconstruct the face values of $\rho$, the velocity components and $P$ using piecewise-linear MUSCL reconstruction. The limiter operates on differences between neighboring cell centers.
2. If either reconstructed normal speed exceeds ten times the larger adjacent cell signal speed $|v_k|+c_s$, use the two cell-centered states on that face. Apply the density and internal energy floors to the reconstructed states before converting them to conserved variables.
3. Compute the mass, momentum and energy fluxes with the selected Riemann solver. For SSP-RK2, take a forward-Euler prediction, reset emptied predictor cells, evaluate the fluxes again and average the two sets of fluxes.
4. Subtract the flux divergence from the original conserved state. If gravity work is active, use the mass flux from this update. Reset emptied cells after each sweep and apply the internal energy floor at the end of the substep.

Periodic face fluxes conserve total mass, momentum and energy up to rounding when gravity, cooling and floor corrections are absent. Sweep alternation reduces directional bias, but grid alignment remains visible in shocks.

(gas-drift)=
## One gravity window

With self-gravity, the default order-two coupled integrator drifts the waves and moves particles and sinks to trial positions. The gas advances using the gravity field saved at the start of the step. The shared end-of-step solve uses all updated gas densities, drifted waves and trial particle positions.

1. With SSP-RK2, predict half the difference between interface work and cell-centered kick work. Limit this provisional correction in either direction by the internal energy above the floor.
2. Apply the opening gravity half kick and the provisional correction. Advance the gas over CFL substeps, accumulating signed mass transfers through each face. Cooling follows each substep when enabled.
3. Use the refreshed field for the closing half kick. Replace the provisional correction and kick work with the work of the measured mass transfers at the average endpoint potential.

The coupled path calls the opening and closing methods directly. Standalone `drift` can refresh the field with a `potential_update` callback when `phi_total` is set. Without a refresh it uses fixed accelerations for each substep. Smooth adiabatic gravity convergence is checked in `tests/gas/test_gas_gravity_centering.py`.

(gas-substeps)=
## CFL substeps

Before each substep the solver computes

$$
\Delta t_\mathrm{CFL}=\frac{\mathrm{cfl}\,\min_k\Delta x_k}
{\max(\max |\mathbf v|,10^{-12}) + \max c_s},\qquad
c_s=\sqrt{\gamma P/\max(\rho,\rho_\mathrm{floor})}.
$$

With time $r$ remaining in the window, the next substep has duration $r/n$, where $n=\max(1,\lceil r/\Delta t_\mathrm{CFL}\rceil)$. The solver raises `FloatingPointError` if the CFL estimate is nonfinite or nonpositive, or if the completed count plus $n$ exceeds `max_substeps`. The bound uses the cell-centered state before the substep. Reconstructed face states and intermediate sweep states can have higher signal speeds.

(gas-gravity)=
## Gravity work

A kick updates velocity and adds the associated kinetic energy change to $E$, preserving the cell's internal energy. Gravity acts along at most three axes.

Let $q=\sum F_\rho\Delta t/\Delta x_k$ be the sum of mass transfers across a face normal to axis $k$. Each neighboring cell receives half of $-q(\bar\Phi_R-\bar\Phi_L)$, with $\bar\Phi$ the average of the endpoint potentials. The periodic sum equals $-\sum\bar\Phi\,\Delta\rho$ in cell units for a conservative density update. For pure self-gravity with a symmetric linear Poisson operator and inactive floors, this cancels the change in gravitational energy up to rounding. When the correction would leave a cell below the thermal floor, the solver adds the difference to `E_guard_injected`.

(gas-floors)=
## Floors

A sweep can empty a cell. If its density falls below `rho_floor`, the solver resets its density to `rho_floor`, its momentum to zero and its energy density to `rho_floor * e_floor`. This reset can add mass. After the hydro substep, the solver also raises each cell's specific internal energy to at least `e_floor`. The gravity correction has a separate guard tracked by `E_guard_injected`. In cold gas collapsing below grid resolution, the guard can contribute appreciably to the thermal energy.

(gas-cooling)=
## Cooling

A finite positive `tcool` activates exponential cooling after every hydro substep. It multiplies the floored internal energy by $\exp(-\Delta t/\texttt{tcool})$ while leaving the kinetic energy unchanged. The solver accumulates the removed energy in `E_radiated`. The factor can lower the internal energy below the floor, which the next hydro step can restore.

(gas-precision)=
## Precision and cost

The state and floating-point temporaries use double precision. Two flux evaluations per SSP-RK2 sweep and the CFL reductions contribute to the cost of each substep. See [Performance and validation](performance_and_validation.md).

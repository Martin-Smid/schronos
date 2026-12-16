# Gas hydrodynamics (`Fluid`)

The default finite-volume Euler solver uses MUSCL reconstruction with the van Leer limiter, HLLC fluxes, SSP-RK2 and alternating sweep directions. These tests run without gravity in a periodic box. See the [numerical scheme](../fluid_class/numerics.md) and [gas validation examples](../fluid_class/performance_and_validation.md).

| Test under `tests/gas/` | Problem | Acceptance checks |
|---|---|---|
| `test_gas_sod_shock_tube.py` | 1D Sod tube against the exact Riemann solution | Mass conservation, density bounds and decreasing mean absolute density error with resolution |
| `test_gas_hydro_sod_multidim.py` | 2D Sod tube along the axes and the diagonal | Axis-aligned 2D result matches 1D bit for bit. The diagonal density error is less than twice the axis-aligned error, and the flow direction error is below 2%. |
| `test_gas_hydro_advection.py` | Smooth density wave in 1D, 2D and 3D against exact translation | Convergence order above 1.6 across the tested resolutions, with mass, momentum and energy conserved to within the test tolerance |
| `test_gas_hydro_sedov.py` | 2D and 3D Sedov–Taylor blasts against the similarity solution | At the finest resolutions, shock-radius errors below 3% in 2D and 7% in 3D. The expansion exponent is within 4% of the analytical value. |
| `test_gas_hydro_isotropy_3d.py` | Spherical shock tube on a $64^3$ grid | Reflection asymmetry below $10^{-12}$, axis-permutation asymmetry below $8\times10^{-3}$, and axis-to-diagonal shock radius difference below 2% |
| `test_gas_hydro_kelvin_helmholtz.py` | 2D shear instability against the linear growth rate | Growth rate within 4% at $N=256$ |

Run an individual script from the repository root, for example `python tests/gas/test_gas_hydro_sedov.py`. The [test catalogue](../tests_catalog.md) also lists checks for free fall, Jeans instability, gravity work, vacuum cells and adaptive CFL substeps.

## Limits

Directional splitting leaves some grid anisotropy even with alternating sweeps. The Sedov test allows a larger axis-to-diagonal radius difference for the default scheme than for the legacy scheme. Shear instability growth depends on resolving the layer, and thermal energy in cold, unresolved collapse is sensitive to the gravity guard.

The bitwise gas restart comparison uses a gravity-free 2D flow. The adiabatic gravity tests cover energy balance, time centering and collapse. See [Run modes and restarts](../run_modes.md) for gas checkpoint behavior and supported integration modes.

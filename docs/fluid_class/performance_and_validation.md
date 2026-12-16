(gas-performance)=
# Performance and validation

## Cost

The gas state holds a density array, a total energy array and one velocity array per active axis. In 3D these five double-precision arrays use $40N^3$ bytes, or 80 MiB at $N=128$. Flux reconstruction and the RK2 predictor allocate additional temporary arrays. For each CFL substep, the default 3D solver evaluates fluxes twice along each of three axes. The complete simulation also computes gravity at the endpoints of the coupled window. Runtime therefore depends on both resolution and the number of CFL substeps.

The examples below run the public tests from the repository root in an environment with the project's dependencies and a CUDA-capable GPU.

(gas-example)=
## Sod shock tube

```bash
python tests/gas/test_gas_sod_shock_tube.py
```

The test evolves the default solver in a dimensionless periodic interval with gravity disabled. Gas starts at rest with $(\rho,P)=(1,1)$ on $[0.25,0.75)$ and $(0.125,0.1)$ elsewhere. The pressure profile is set through `gas.E = pressure / (gas.gamma - 1)`. The box has two jumps. The test compares density on the right half at $t=0.1$, before the waves from the two jumps meet, against the exact solution for the jump at $x=0.75$.

The accepted mean absolute density errors are below 0.015 at $N=200$ and 0.008 at $N=400$. The finer error must also be below 75% of the coarser one. The test checks relative mass conservation to $10^{-12}$ and bounds density to within $10^{-3}$ of the initial range at $N=200$.

(gas-example-collapse)=
## Cold sphere in free fall

```bash
python tests/gas/test_gas_free_fall_collapse.py
```

The simulation evolves a $10^{11}$ Msun sphere of radius 5 kpc on a $64^3$ grid with gas self-gravity. The periodic box is $[-10,10)^3$ kpc. The density outside the sphere starts at one-thousandth of the interior density. The initial reference sound speed is 1 km/s. [`free_fall_estimate`](gas-free-fall) gives about 18.5 Myr and a step of about 0.185 Myr.

The test samples the half-mass radius after the closing gravity kick and compares it with the pressure-free solution. At $t/t_\mathrm{ff}=0.25$, 0.50 and 0.75, the absolute tolerances on $r_{50}(t)/r_{50}(0)$ are 0.02, 0.04 and 0.08. The test also requires the peak density to occur between $0.9\,t_\mathrm{ff}$ and $1.25\,t_\mathrm{ff}$ and to exceed 20 times the initial maximum. The reference collapse ends at a point, so the grid-scale density peak and thermal state depend on resolution.

(gas-tests)=
## Further tests

| Script under `tests/gas/` | Coverage |
|---|---|
| `test_gas_hydro_advection.py` | Smooth density-wave advection in 1D, 2D and 3D against exact translation. The measured convergence order across the test resolutions must exceed 1.6. |
| `test_gas_hydro_sod_multidim.py` | Axis-aligned and diagonal shocks, including the error in the direction of the post-shock flow. |
| `test_gas_hydro_sedov.py` | Sedov blast radius, growth exponent and axis-to-diagonal anisotropy for the legacy and default schemes. |
| `test_gas_hydro_isotropy_3d.py`, `test_gas_hydro_kelvin_helmholtz.py` | Symmetry of a spherical shock and growth of a resolved 2D shear instability. |
| `test_gas_jeans_instability.py` | Unstable growth and stable oscillation with self-gravity, against linear theory. |
| `test_gas_gravity_centering.py`, `test_gas_gravity_work_conservation.py` | Second-order time convergence on a smooth coupled problem and conservation with interface gravity work. |
| `test_gas_internal_energy_positive.py`, `test_gas_vacuum_cell_velocity.py`, `test_gas_vacuum_hole_between_flows.py` | Thermal floor under gravity, cell resets and near-vacuum flux behavior. |
| `test_gas_adaptive_substeps.py`, `test_gas_numerics_options.py` | CFL reevaluation, contact resolution, sweep alternation and periodic conservation across the numerical options. |
| `test_gas_checkpoint_restart.py` | Bitwise continuation of a 2D gravity-free flow after odd and even saved steps, including multiple CFL substeps per step and legacy metadata handling. See [Run modes and restarts](../run_modes.md). |

Sink tests under `tests/sink/` exercise gas accretion mass, momentum and energy accounting, and the Eddington cap.

(gas-unverified)=
## Validation limits

The default Sedov test allows larger differences between axis and diagonal shock radii than the legacy configuration. Shear instability growth also depends on resolving the layer. With strong cooling or a cold collapse, energy added by the floors and the gravity guard can affect the thermal state. Inspect those contributions when interpreting energy diagnostics.

The gas restart test focuses on the hydro state and substep parity in a gravity-free flow. Its exact array comparison is specific to the tested environment and does not establish bitwise equality across GPU architectures or dependency versions.

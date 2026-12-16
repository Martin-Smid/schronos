# Changelog

## 0.1.0 (unreleased)

- Include wave self-interaction in sponge energy accounting and in the optional event audit (`dU_self`). Existing energy logs retain their layout.
- Add independent tests of absorption, gravity, energy, periodic sink forces and wave convergence. Require Python assertions for the test runner.

First public version of SCHRONOS, exported from the private development repository without its history.

- Spectral (FFT) Schroedinger-Poisson solver on GPU (CuPy), 1D/2D/3D, orders 2/4/6, N-component (spin) fields.
- Coupled baryonic components: collisionless N-body particles, finite-volume gas (HLLC, SSP-RK2) and sink particles.
- Time-centred gravity coupling of all components in the order-2 scheme (second order in time, see the validation pages).
- Comoving-frame (cosmology) mode with adaptive step, checkpoint/restart, nonlinear-optics use of the same solver.
- Import package renamed from the development name to `schronos`. Default output folder is `schronos_output` in the
  working directory. `import schronos` works without CuPy.
- Hydrodynamic class renamed from the development name `NBodyGas` to `Fluid` (`from schronos import Fluid`). Checkpoints written
  under the old name still load and resume.
- Gravity of the N-body particles (periodic boundaries): the spectral gradient of the potential of a bare CIC point source rang at the grid
  scale and gave wrong, even repulsive, forces for axially aligned pairs. Particles are now Gaussian-shaped bodies (rms 0.85 dx, a symmetric
  filter on the particle density and on the force grids the particles read; waves, gas and sinks are unchanged). Pair forces agree with the
  Ewald sum to about 2 % beyond 4 dx; the force is softened below about 3 dx. **Results of runs with particles differ from earlier versions
  and are not bitwise comparable; checkpoints written by earlier versions still load.** The linear growth of the particle density in
  comoving runs is reduced by exp(-(0.85 K dx)^2) for a mode K.
- Restart guarantees stated and tested separately: checkpoint serialization is bitwise; continuation of configurations without N-body
  particles is bitwise; continuation with particles is reproducible to rounding only (atomic CIC deposit), within the scatter of
  uninterrupted runs (`tests/other/test_restart_particles.py`).
- The unfiltered force grids are no longer computed when only particles read them (psi + Baryons, psi + Baryons + sink), saving three inverse
  FFTs per force evaluation; gas still gets them.
- i-SPin (`self_int_model='ispin'`) is refused for spin >= 1 `Wave_vector_class` fields, which evolve in the spherical basis; pass the
  Cartesian components as separate `Wave_function` objects.
- A soliton profile is rescaled to `desired_soliton_mass` independently of the working directory.
- Optional yt support for 3D density slices and line-of-sight projections (install the plots extra).

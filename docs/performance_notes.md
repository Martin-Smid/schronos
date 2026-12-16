# Performance notes

## What is faster and what it needs

- **CIC interpolation and deposit of N-body particles** run in one CUDA kernel each (`schronos/Classes/Nbody_classes/NBody.py`). The deposit uses double-precision `atomicAdd`, so the **GPU needs compute capability >= 6.0** (P100, A100, RTX 20xx/30xx and newer).
- **Sink environment acceleration** caches the Gaussian spectra (`SinkNBody._cached_spectrum` in `Sink_N_Body.py`). While a sink with softening is used the GPU holds two extra $N^3$ `float64` arrays: about +2 GB at $N=512$, +16 GB at $N=1024$.
- Fewer device-to-host transfers per step (Poisson zero mode, analytic sink potential, sink accelerations).
- Kinetic-energy diagnostics use Parseval's theorem: 2 FFTs instead of 8 per wave function.

See [sink timings](sink_nbody_class/performance_and_validation.md) for measurements by grid size and sink count.

## Reproducibility

- Compare different releases with numerical tolerances. The treatment of Nyquist modes affects sink forces, and batching changes the order of floating-point sums. Restart guarantees apply to a fixed implementation and environment.
- The logged `E_total` is evaluated for a $\psi$ synchronised with the end of the step ([Sinks numerics](sink_nbody_class/numerics.md)); `softening_cusp=None` means `softening_bh` ([Sinks](sink_nbody_class/index.md)).

## Reproducibility

- Runs **without particles** are bitwise reproducible.
- With N-body particles the deposit uses atomic adds in an order the GPU decides, so two runs of the same input can differ at the $10^{-16}$ level; this was seen already with 50 particles on $32^3$ (ten uninterrupted runs: $\psi$ $6\times10^{-16}$, velocities $2\times10^{-16}$ of the maxima). A restart adds nothing to this scatter ([restart guarantees](restart-guarantees)).
- In extreme cases (e.g. a very massive sink that swallows all particles) such differences are amplified exponentially after the accretion and can reach $10^{-10}$ of $\psi$ after thousands of steps.

## Energy logs and reference sets

`K_total` and `E_total` change at $10^{-16}$ relative, but the logged `K_flow` $= K - U_\mathrm{quantum}$ changes at $10^{-12}$ to $10^{-8}$ relative (absolute $10^{-6}$ to $10^{-4}$ for $U_\mathrm{quantum}\sim3\times10^{9}$) because of the Parseval form. Compare `energy_values` of reference sets with a tolerance, or regenerate the set.

## Tests of the optimised paths

| Test | Checks |
|---|---|
| `tests/other/test_opt_host_sync.py` | Poisson zero mode set by index and the analytic sink potential with fewer host transfers equal the original code bit for bit |
| `tests/other/test_diagnostics_kinetic_parseval.py` | Parseval kinetic energy equals the 8-FFT gradient form to $10^{-12}$ relative (even/odd $N$, 2D) |
| `tests/other/test_energy_log_synchronised.py` | logged `E_total` drift is $O(h^2)$ for a flowing state |
| `tests/sink/test_sink_reciprocal_cache.py` | cached spectra give bitwise the original sink acceleration, also after cache invalidation |
| `tests/sink/test_sink_zero_mass_no_warning.py` | no NumPy warning for a sink of zero mass |
| `tests/particle/test_particle_interpolation_equivalence.py` | CUDA interpolation equals the original 24-gather code bit for bit (edges, wrap, non-finite input) |
| `tests/particle/test_particle_deposit_equivalence.py` | CUDA deposit equals the original `scatter_add` (bitwise without shared cells, $10^{-13}$ otherwise) |

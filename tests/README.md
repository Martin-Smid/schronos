# Tests and benchmarks

These files are intentionally plain Python scripts, so they can be opened and
run directly in PyCharm without configuring pytest.

Scripts are grouped by component in `gas/`, `particle/`, `sink/`, `ULDM/`
(including `ULDM/optics/`), `other/`, and `spin/`.
See the [test catalogue](../docs/tests_catalog.md) for standalone scripts and
the references used by individual checks.

## Regression and physical validation

From the repository root, activate the simulation's Python environment, then run:

```bash
python tests/run_all.py
python tests/run_all.py --suite regression
python tests/run_all.py --suite validation
```

The no-argument command runs both suites in the existing order. The regression
suite checks behavior such as input validation, checkpoint/restart, conservation
accounting, and output files. The physical validation suite checks model
predictions against analytic solutions, reference problems, and convergence
criteria.

Add `--list` to any of these commands to see the registered scripts and their
purpose without importing CuPy. For instance, use
`python tests/run_all.py --suite validation --list` to find the registered tests
for Sod, Jeans instability, soliton orbits, and optical propagation.

The runner uses CuPy and the same CUDA environment as the simulation. It exits
with a nonzero status on failure and prints `ALL TESTS PASSED` on success.
The full run includes long orbit and convergence checks. One Windows run on
an RTX 3070 Laptop GPU took about 48 minutes. To run an individual check, use
a command such as
`python tests/sink/test_sink_pending_accretion.py`.

Use plain Python with assertions enabled. The runner reports expected and completed cases. Each registered script normally contributes one case. Adaptive cosmology contributes seven. The tests in `REQUIRED` must explicitly confirm completion. A missing result, a reported skip or an inconclusive required case fails the run. Older checks signal failure by raising an exception.

Run `python tests/other/test_runner_contract.py` to check these failure paths without a GPU. The adaptive timing benchmark is separate (`python tests/other/test_cosmology_adaptive.py cost`). Spin tests run separately.

### Standalone validation and research scripts

| Area | Entry points |
| --- | --- |
| Gas | [Kelvin–Helmholtz instability](gas/test_gas_hydro_kelvin_helmholtz.py) |
| ULDM | [Dressed soliton](other/test_dressed_soliton.py), [spatial convergence](ULDM/convergence_N.py), [time-step convergence](ULDM/convergence_h.py) |
| Sinks | [Dynamical friction](sink/sink_friction.py), [parameter scan](sink/sink_friction_scan.py), and [energy conservation](sink/sink_energy_conservation.py) |
| Spin | [Spin test and measurement guide](spin/README.md) |


### Stored regression references

Bitwise reference sets are hardware specific and are kept by the maintainer; they are not part of this distribution.

`other/test_evolution_output_files.py` (in `run_all.py`, N = 16, about 1 min): `particle_trajectory.csv` has a row for every time $0 \ldots t_\mathrm{total}$, `max_locations.txt` has `t = 0` once and `num_steps + 1` rows, the text files get their header after a resume into a new `output_directory`, and the radial profile at a save step is centred on the density maximum of the saved state.

## Performance and profiling

Run these scripts individually on the GPU you want to measure. Record the GPU,
grid size, step count, and diagnostics configuration when comparing timings.

| Measurement | Example command |
| --- | --- |
| Solver scaling | `python tests/ULDM/benchmark_performance.py --mode scaling --N 32 64` |
| Peak GPU memory | `python tests/ULDM/benchmark_performance.py --mode memory --N 32 64` |
| Periodic vs isolated Poisson cost | `python tests/ULDM/bench_isolated_poisson.py` |
| Baryon step profiling | `python tests/ULDM/profile_baryon_step.py --mode timeline --N 64` |

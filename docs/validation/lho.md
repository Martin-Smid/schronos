# Harmonic oscillator (exact reference)

**What.** The Schrödinger solver alone (`use_units=False`, `use_gravity=False`, `static_potential` $V=\sum_i\omega_i^2x_i^2/2$) against the exact solutions of the linear
harmonic oscillator. Setup: [Units-free mode](../units_free_mode.md).

**Tests.**

| Test | Checks |
|---|---|
| {gh}`tests/ULDM/test_lho_analytic.py` | excited eigenstate $n=(2,1,1)$ in 1D, 2D, 3D with anisotropic $\omega$; displaced Gaussian (coherent state) in 3D; order 2 error falls by 4 when $h$ is halved; order 4 far below order 2; mass and energy conserved; the analytic helpers of `Schrodinger_eq_functions.py` against textbook formulas |
| {gh}`tests/other/test_lho_analytic.py` | 1D ground, coherent and squeezed states: stationarity, $\langle x\rangle(t)=x_0\cos\omega t$, $\langle x^2\rangle(t)$ |

The exact solutions are written independently of the solver (`tests/ULDM/lho_analytic/lho_common.py`). Grid $N=32$, box 16, snapshots at $t=0,T/2,T$.

**Run.** `python tests/ULDM/test_lho_analytic.py`. Figures and scans over $h$ and $N$ for all three dimensions:

```
python tests/ULDM/lho_analytic/lho_run.py --dims 1 2 3 --suites series hscan nscan --out <results_dir>
python tests/ULDM/lho_analytic/lho_plot.py <results_dir>
```

**Result.** The order-2 error falls by 4 when $h$ is halved; order-4 errors are far below order 2. Test limits: relative energy drift $<10^{-5}$, mass $<10^{-11}$. The limits are about 3 times the values measured on an RTX 3070.

**Limits.** Only a quadratic potential, a periodic box, no gravity. Interior snapshots of order 2 are stored before the closing half kick; the test synchronises them (see [Units-free mode](../units_free_mode.md)).

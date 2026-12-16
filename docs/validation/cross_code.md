# Cross-code comparison (method)

The solver can be compared with other public fuzzy-dark-matter codes on the **same initial condition**. This page describes the method and the scripts only.

**Principle.** The initial condition $\psi_0$ is written once by our code and read unchanged by every code. Units, $G$, $\hbar/m$, box, grid and step count are identical
(`matched` mode: the other code's constants are overridden to our values, so differences come from the algorithms only; a `native` mode keeps its own constants).
All quantities (mass, energy, peak density, radial profile, phase rate) are computed from the saved $\psi$ snapshots of both codes with the same estimators.

**Codes.** jaxion (version 0.0.13, GPU, library unmodified) and PyUltraLight (CPU, commit `f80c1f22`, two cosmetic fixes for Windows, physics untouched).
Both are pure Schrödinger-Poisson in a periodic box, second-order kick-drift-kick split step with an FFT Poisson solver. They run in their own environments.

**Problems** (box 20 kpc, pure Schrödinger-Poisson, no baryons): a free Gaussian packet (exact solution), a stationary soliton, a soliton merger. The error measure is the relative $L_2$ norm of $\psi$.
Scans over the time step $h$ and the resolution $N$ give the observed convergence order; the references for soliton and merger are our own order-4 run with 4 times more steps (or $N=256$).

The three-code benchmark lives in `tests/ULDM/crosscode_L2/`. For PyUltraLight, set `PYUL_SRC` to its source directory and `PYUL_PATCHED` to the directory containing `PyUltraLight_win.py`. See `run_pyul.py` for the two required edits.

Typical workflow of the $L_2$ benchmark (from the repository root):

```
python tests/ULDM/crosscode_L2/make_ic.py <problem> 64
python tests/ULDM/crosscode_L2/run_ours.py <problem>
python tests/ULDM/crosscode_L2/collect_L2.py <problem>
```

**Cautions.** The initial-condition generators differ between codes (PyUltraLight paints its own tabulated soliton), so identical $\psi_0$ is imposed. Differences of the logged energy partly come from the
phase of the stored $\psi$ in the merged kick-drift-kick scheme, not from the dynamics: compare energies computed from synchronised snapshots. Results of the comparison are not part of this documentation.

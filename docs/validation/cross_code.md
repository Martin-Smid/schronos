# Cross-code comparison

Compare the final complex field at the same physical time, resolution and number of steps. SCHRONOS (order 2), jaxion 0.0.13 and PyUltraLight (revision `f80c1f22`) use closely related split-step and periodic FFT methods. Small pair differences test consistency. A common error can survive all three implementations.

## Reproduce the comparison

Run from the repository root in the appropriate environment for each code. For a first Gaussian comparison:

```bash
python tests/ULDM/crosscode_L2/make_ic.py gauss 32 64 128 256
python tests/ULDM/crosscode_L2/run_ours.py gauss
python tests/ULDM/crosscode_L2/run_jaxion.py gauss
python tests/ULDM/crosscode_L2/collect_L2.py gauss
```

Generate all four resolutions first because each driver uses the schedule in `l2_common.jobs`. To include PyUltraLight, set `PYUL_SRC` to the source directory and `PYUL_PATCHED` to the directory containing `PyUltraLight_win.py`. See `run_pyul.py` for its two Windows edits. With the PyUltraLight interpreter run `python -I tests/ULDM/crosscode_L2/run_pyul.py gauss` before collection.

Use `soliton` or `merger` in place of `gauss`. Use a fresh results directory for each setup. The drivers reuse existing outputs. Final snapshots record grid size, order, step count and step duration but lack a hash of the initial field or a record of the potential gauge. Verify the input files, physical constants, normalization and zero Fourier mode of the potential before interpreting phase differences. The collector checks the stored metadata and excludes `_native` runs because the jaxion driver can retain constants from a previous matched run.

## Read the tables

`tests/ULDM/results/crosscode_L2_fixed_ic/` contains `L2_code_to_code.csv` (pairs), `L2_all.csv` (reference comparisons), `L2_orders_h.csv` (descriptive slopes) and `L2_tables.md`. For fields $a$ and $b$, the second field is the reference.

- `L2` is $\lVert a-b\rVert_2/\lVert b\rVert_2$.
- `L2_aligned` minimizes that difference over one constant phase multiplying $b$. It can hide an incorrect phase rate.
- `L2rho` compares $|a|^2$ and $|b|^2$ with the same relative norm.

The plots use raw complex errors. The analytic Gaussian evolves freely. Its small mass ($10^{-8}\,M_\odot$) makes residual self-gravity negligible for most purposes, but codes with gravity enabled need not agree with the free solution down to roundoff.

The soliton and merger references are SCHRONOS order-4 runs. `same` uses four times the largest scheduled step count on the same grid. `n256` uses twice that scheduled count on a $256^3$ grid, sampled at the coarser nodes. At $N=256$ this only compares time integration and method. The numerical references cannot establish which solver is more accurate.

For a numerical reference on grid $N$ with $s$ steps, `ref_dh` and `ref_dN` give raw relative changes against additional order-4 runs at $(N,2s)$ and $(2N,s)$, respectively. The default order-4 schedule includes both refinements for the same-grid references at $N=64$ and $128$. The $N=256$ comparison has no $512^3$ run. Missing deltas leave the uncertainty unresolved. Refinement differences are sensitivity estimates, not error bounds. Do not rank codes at differences comparable to either estimate.

For cross-grid comparisons the collector checks the shared physical parameters and the initial complex field at common nodes (relative tolerance $10^{-10}$). The merger starts at $x=\pm 2.0702$ kpc on every grid with a fixed periodic boost. The output directory separates these runs from older runs with grid-dependent separation. Regenerate the initial fields and all code outputs together.

Missing references and rejected comparisons appear in `ref_same` and `ref_n256`. Missing errors stay blank in CSV. Only complete time scans with usable errors receive raw slopes. A fit alone cannot demonstrate asymptotic convergence. Check the error floor, repeat with smaller steps and test spatial refinement separately.

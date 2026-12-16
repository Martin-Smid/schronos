"""Driver of the LHO comparison. Run from the repository root:

    python tests/ULDM/lho_analytic/lho_run.py --dims 1 2 3 --suites series hscan nscan --out tests/ULDM/results/lho_analytic

Suites (L = 16, N = 64 unless --N is given, T_p = 2 pi / omega_1 = 2 pi):
  series : every case, orders 2 and 4, 4 periods, 32 snapshots; h = T_p / 400 (order 2) and T_p / 100 (order 4)
  hscan  : every case, orders 2 and 4, 2 periods, h = T_p / m with m = 32, 64, 128, 256, 512 (strict_time_step is off)
  nscan  : every case, order 4, 1 period, h = T_p / 800, N = 12, 16, 20, 24, 32, 48, 64
Output: <out>/lho_d<dim>_<suite>.json (summaries) and <out>/lho_d<dim>_series.npz (time series). Nothing else is written; the snapshot
folders of each run are in a temporary directory that is removed after the run."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

import lho_common as lc

TP = 2 * np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--suites", nargs="+", default=["series", "hscan", "nscan"])
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--cases", nargs="*", default=None, help="names of cases (default all)")
    ap.add_argument("--hscan-m", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--nscan-N", type=int, nargs="+", default=[12, 16, 20, 24, 32, 48, 64])
    ap.add_argument("--out", default="tests/ULDM/results/lho_analytic")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lc.selftest()
    for d in a.dims:
        cases = [c for c in lc.standard_cases(d) if a.cases is None or c.name in a.cases]
        if d == 1:   # in 1D the aniso and iso variants coincide (only omega_1 = 1 exists)
            cases = [c for c in cases if not c.name.endswith("_aniso") or c.name == "excited_aniso"]
        for suite in a.suites:
            rows, series = [], {}
            for c in cases:
                if suite == "series":
                    jobs = [(2, TP / 400), (4, TP / 100)]
                    runs = [(a.N, o, h, 4 * TP, 32) for o, h in jobs]
                elif suite == "hscan":
                    runs = [(a.N, o, TP / m, 2 * TP, 8) for o in (2, 4) for m in a.hscan_m]
                else:
                    runs = [(n, 4, TP / 800, TP, 4) for n in a.nscan_N]
                for N, o, h, T, ns in runs:
                    r = lc.run_case(c, N, a.L, o, h, T, ns)
                    s = lc.summarise(r, c)
                    s.update(dim=d, case=c.name, N=N, order=o, h=h, T=T, h_advised=r["h_advised"], wall=r["wall"], steps=r["steps"])
                    rows.append(s)
                    if suite == "series":
                        key = f"{c.name}_o{o}"
                        for k in ("t", "err", "err_raw", "energy", "mass", "centre", "centre_exact", "var", "var_exact"):
                            series[f"{key}_{k}"] = r[k]
                    print(f"d={d} {suite} {c.name} N={N} o={o} h={h:.5f}: err_max {s['err_max']:.2e} E_drift {s['E_drift']:.1e} "
                          f"centre {s['centre_err']:.1e} width {s['width_err']:.1e} ({r['wall']:.1f} s)", flush=True)
            with open(out / f"lho_d{d}_{suite}.json", "w") as f:
                json.dump(rows, f, indent=1)
            if series:
                np.savez(out / f"lho_d{d}_series.npz", **series)


if __name__ == "__main__":
    main()

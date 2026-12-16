"""Collect cross-code L2 measurements. Use collect_L2.py [gauss|soliton|merger ...].

Inputs are the matched final snapshots and shared initial conditions in
tests/ULDM/results/crosscode_L2_fixed_ic/. See docs/validation/cross_code.md for limits.
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import l2_common as C

NAME = re.compile(r"(\w+?)_(gauss|soliton|merger)_N(\d+)_s(\d+)_o(\d)(_native)?$")
LABEL = {("ours", 2): "ours o2", ("ours", 4): "ours o4", ("jaxion", 2): "jaxion", ("pyul", 2): "PyUL"}
COLOR = {"ours o2": "C0", "ours o4": "C3", "jaxion": "C2", "PyUL": "C1"}
IC_TOL = 1e-10  # roundoff allowance for identical samples, not a discretization-error budget


def check_field(psi, N, path):
    if psi.shape != (N, N, N) or not np.isfinite(psi).all() or not np.any(psi):
        raise ValueError(f"{path}: expected a finite, nonzero field of shape {(N, N, N)}")


@lru_cache(maxsize=2)
def initial(problem, N):
    meta, psi0 = C.load_ic_meta(problem, N)
    path = C.ic_path(problem, N)
    check_field(psi0, N, path)
    expected = dict(N=N, L=C.L, T=C.PROBLEMS[problem]["T"], m_ev=C.M_EV)
    if str(meta["problem"]) != problem or any(
        not np.isclose(float(meta[k]), x, rtol=1e-12, atol=0) for k, x in expected.items()
    ):
        raise ValueError(f"{path}: inconsistent problem, grid, box, duration or boson mass")
    for k in ("G", "hbt"):
        if not np.isfinite(meta[k]) or meta[k] <= 0:
            raise ValueError(f"{path}: invalid {k}")
    if C.PROBLEMS[problem]["analytic"] and C.l2(psi0, C.gauss_exact(N, 0, float(meta["hbt"]))) > IC_TOL:
        raise ValueError(f"{path}: initial packet differs from the free Gaussian")
    return meta, psi0


@lru_cache(maxsize=3)
def psi_of(key):
    _, problem, N, steps, order = key
    path = C.OUTDIR / (C.run_name(*key) + ".npz")
    with np.load(path) as data:
        if any(data[k] != x for k, x in (("N", N), ("steps", steps), ("order", order))):
            raise ValueError(f"{path}: filename and snapshot metadata disagree")
        if steps <= 0 or not np.isclose(float(data["h"]) * steps, C.PROBLEMS[problem]["T"], rtol=1e-12, atol=0):
            raise ValueError(f"{path}: inconsistent final time")
        psi = data["psi"]
    check_field(psi, N, path)
    return psi


def index():
    runs = set()
    for path in C.OUTDIR.glob("*.npz"):
        match = NAME.fullmatch(path.stem)
        if not match:
            continue
        code, problem, N, steps, order, native = match.groups()
        if native:
            print(f"Excluded {path.name}: native constants and physical duration unverified")
        elif (code, int(order)) in LABEL:
            runs.add((code, problem, int(N), int(steps), int(order)))
    return runs


def differences(a, b, suffix=""):
    return {"L2" + suffix: C.l2(a, b), "L2_aligned" + suffix: C.l2_phase_free(a, b),
            "L2rho" + suffix: C.l2rho(a, b)}


@lru_cache(maxsize=None)
def compare_ic(problem, N, fine):
    """Check that the two initial fields coincide at common physical grid points."""
    if fine % N:
        return "non-nested grids", np.nan
    if not C.ic_path(problem, fine).is_file():
        return "missing reference IC", np.nan
    meta, coarse = initial(problem, N)
    other, dense = initial(problem, fine)
    err = C.l2(coarse, C.restrict(dense, N))
    keys = ["G", "hbt"]
    if problem == "merger":
        keys.extend(["x0", "v_boost"])
    for k in keys:
        if k not in meta or k not in other or not np.isclose(meta[k], other[k], rtol=1e-12, atol=0):
            return f"unmatched {k}", err
    return ("matched" if err <= IC_TOL else "unmatched initial field"), err


def numerical_key(problem, N, steps):
    return "ours", problem, N, steps, 4


def refinement(problem, N, steps, runs):
    """Raw L2 changes for two independent refinements. Neither is an error bound."""
    base = psi_of(numerical_key(problem, N, steps))
    finer_h = numerical_key(problem, N, steps * 2)
    finer_N = numerical_key(problem, 2 * N, steps)
    dh = C.l2(base, psi_of(finer_h)) if finer_h in runs else np.nan
    dn = np.nan
    if finer_N in runs and compare_ic(problem, N, 2 * N)[0] == "matched":
        dn = C.l2(base, C.restrict(psi_of(finer_N), N))
    return dh, dn


def compare_reference(problem, N, psi, runs, kind, refinements):
    P = C.PROBLEMS[problem]
    status = "ref_" + kind
    if P["analytic"]:
        if kind == "n256":
            return {status: "not applicable"}
        meta, _ = initial(problem, N)
        ref = C.gauss_exact(N, float(meta["T"]), float(meta["hbt"]))
        return {status: "free Gaussian", **differences(psi, ref, "_same")}
    grid, factor = (N, 4) if kind == "same" else (256, 2)
    steps = P["steps"][-1] * factor
    key = numerical_key(problem, grid, steps)
    if key not in runs:
        return {status: f"missing {C.run_name(*key)}"}
    result = {}
    if grid != N:
        match, err = compare_ic(problem, N, grid)
        result["L2_ic_n256"] = err
        if match != "matched":
            return {status: match, **result}
    if key not in refinements:
        refinements[key] = refinement(problem, grid, steps, runs)
    dh, dn = refinements[key]
    result[status] = ("numerical, refinement deltas available" if np.isfinite(dh + dn)
                      else "numerical, uncertainty unresolved")
    result[f"ref_dh_{kind}"], result[f"ref_dN_{kind}"] = dh, dn
    ref = C.restrict(psi_of(key), N)
    return {**result, **differences(psi, ref, "_" + kind)}


def orders(df):
    """Descriptive slopes only. Explicitly record missing or unusable h scans."""
    rows = []
    for (problem, N, code), group in df[df.N.isin(C.HSCAN_N)].groupby(["problem", "N", "code"]):
        steps = C.PROBLEMS[problem]["steps"]
        g = group[group.steps.isin(steps)].sort_values("h")
        row = dict(problem=problem, N=N, code=code, n_points=len(g), status="incomplete h scan")
        if sorted(g.steps) == sorted(steps):
            row["status"] = g.ref_same.iloc[0]
            if g.L2_same.isna().any():
                row["status"] = "missing reference"
            elif (g.L2_same <= 20 * np.finfo(float).eps).any():
                row["status"] = "at floating-point floor"
            else:
                pair, fit = C.observed_order(g.h, g.L2_same)
                row.update(h_min=g.h.min(), h_max=g.h.max(), err_at_hmin=g.L2_same.iloc[0],
                           err_at_hmax=g.L2_same.iloc[-1], pair_orders=" ".join(f"{x:.2f}" for x in pair),
                           fit_order=fit)
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=["problem", "N", "code", "n_points", "status", "h_min", "h_max",
                                              "err_at_hmin", "err_at_hmax", "pair_orders", "fit_order"])


def md(tab):
    """Plain markdown table (no tabulate dependency)."""
    fmt = lambda v: f"{v:.3e}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in tab.itertuples(index=False)]
    return chr(10).join(lines)


def main(problems):
    initial.cache_clear()
    psi_of.cache_clear()
    compare_ic.cache_clear()
    runs = index()
    rows, c2c, refinements = [], [], {}
    for problem in problems:
        P = C.PROBLEMS[problem]
        inputs = sorted(k for k in runs if k[1] == problem and k[3] <= P["steps"][-1])
        if not inputs:
            print(f"{problem}: no matched measurements")
            continue
        for key in inputs:
            code, _, N, steps, order = key
            meta, psi0 = initial(problem, N)
            hbt, G, T = float(meta["hbt"]), float(meta["G"]), float(meta["T"])
            psi = psi_of(key)
            d, d0 = C.diagnostics(psi, hbt, G), C.diagnostics(psi0, hbt, G)
            enorm = d0["K"] + abs(d0["W"])
            row = dict(problem=problem, N=N, code=LABEL[(code, order)], steps=steps, h=T / steps,
                       mass_drift=abs(d["mass"] / d0["mass"] - 1), dE_rel=abs(d["E"] - d0["E"]) / enorm if enorm > 0 else np.nan,
                       L2_same=np.nan, L2_n256=np.nan, L2_aligned_same=np.nan, L2_aligned_n256=np.nan,
                       L2rho_same=np.nan, L2rho_n256=np.nan)
            for kind in ("same", "n256"):
                row.update(compare_reference(problem, N, psi, runs, kind, refinements))
            if problem == "soliton":
                row["drift_phasefree"] = C.l2_phase_free(psi, psi0)
                row["drift_rho"] = C.l2rho(psi, psi0)
            rows.append(row)

        # A pair need not include SCHRONOS. The second member sets the normalization.
        for N, steps in sorted({(k[2], k[3]) for k in inputs if k[4] == 2}):
            keys = [(code, problem, N, steps, 2) for code in ("ours", "jaxion", "pyul")]
            for left, right in combinations([k for k in keys if k in runs], 2):
                pair = f"{LABEL[left[0], 2]} - {LABEL[right[0], 2]}"
                c2c.append(dict(problem=problem, N=N, steps=steps, h=P["T"] / steps, pair=pair,
                                **differences(psi_of(left), psi_of(right))))
    df = pd.DataFrame(rows)
    cc = pd.DataFrame(c2c, columns=["problem", "N", "steps", "h", "pair", "L2", "L2_aligned", "L2rho"])
    if df.empty:
        raise SystemExit(f"No matched runs in {C.OUTDIR}. No tables updated.")
    df.to_csv(C.RES / "L2_all.csv", index=False)
    cc.to_csv(C.RES / "L2_code_to_code.csv", index=False)
    od = orders(df)
    od.to_csv(C.RES / "L2_orders_h.csv", index=False)
    for name in ("ref_same", "ref_n256"):
        print(name, df[name].value_counts().to_dict())

    # ---- markdown tables ----
    with open(C.RES / "L2_tables.md", "w") as f:
        f.write("# L2 cross-code tables (auto-generated by collect_L2.py)\n\nL2 = raw field, L2_aligned = global phase removed, L2rho = density. Numerical references are SCHRONOS order 4. Refinement deltas are not error bounds.\n\n")
        for title, tab in (("Raw time slopes (check reference status)", od), ("Code-to-code L2", cc), ("All runs", df)):
            f.write(f"## {title}\n\n")
            if len(tab):
                f.write(md(tab) + "\n\n")

    # ---- figures ----
    for problem in problems:
        d = df[df.problem == problem]
        if d.empty:
            continue
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        for N, ls in zip(C.HSCAN_N, ("-", "--")):
            for code, g in d[d.N == N].groupby("code"):
                if "L2_same" in g and g.L2_same.notna().any():
                    g = g.sort_values("h")
                    ax[0].loglog(g.h, g.L2_same, ls, marker="o", color=COLOR[code], label=f"{code} N={N}")
        hh = np.array(C.PROBLEMS[problem]["steps"], float)
        hh = C.PROBLEMS[problem]["T"] / hh
        for p, lab in ((2, "h^2"), (4, "h^4")):
            ax[0].loglog(hh, 0.3 * ax[0].get_ylim()[1] * (hh / hh.max()) ** p, ":", color="gray", label=lab) if ax[0].lines else None
        ax[0].set(xlabel="h [Gyr]", ylabel="relative L2 of psi vs reference", title=f"{problem}: time-step convergence")
        n = d[(d.steps == C.PROBLEMS[problem]["steps"][-1])]
        col = "L2_same" if C.PROBLEMS[problem]["analytic"] else "L2_n256"
        if col == "L2_n256":
            n = n[n.N < 256]
        if col in n:
            for code, g in n[n[col].notna()].groupby("code"):
                g = g.sort_values("N")
                ax[1].semilogy(g.N, g[col].replace(0, np.nan), marker="o", color=COLOR[code], label=code)
        ax[1].set(xlabel="N", ylabel="relative L2 of psi", title=f"{problem}: resolution at the smallest h")
        c = cc[cc.problem == problem] if len(cc) else cc
        for pair, g in (c.groupby("pair") if len(c) else []):
            for N, ls in zip(C.HSCAN_N, ("-", "--")):
                gg = g[g.N == N].sort_values("h")
                if len(gg):
                    ax[2].loglog(gg.h, gg.L2, ls, marker="s", label=f"{pair} N={N}")
        ax[2].set(xlabel="h [Gyr]", ylabel="L2 difference of psi", title=f"{problem}: code-to-code")
        for a in ax:
            if a.lines:
                a.legend(fontsize=7)
            else:
                a.text(0.5, 0.5, "No comparable data", ha="center", transform=a.transAxes)
        fig.tight_layout()
        fig.savefig(C.RES / f"L2_{problem}.png", dpi=130)
        plt.close(fig)
    print(od.to_string() if len(od) else "no h-scan data")
    print(cc.groupby(["problem", "pair"]).L2.agg(["min", "max", "count"]).to_string() if len(cc) else "no code-to-code pairs yet")


if __name__ == "__main__":
    main(sys.argv[1:] or list(C.PROBLEMS))

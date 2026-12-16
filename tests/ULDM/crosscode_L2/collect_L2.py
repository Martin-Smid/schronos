"""Cross-code L2 benchmark: reads results/crosscode_L2/out/*.npz (any subset), writes tables (CSV + markdown) and figures (PNG) to
results/crosscode_L2/. Run from anywhere:  python tests/ULDM/crosscode_L2/collect_L2.py [problem ...]
References: gauss = exact free solution; soliton / merger = ours order 4 with 4x more steps at the same N (h-scan) or at N = 256 with
2x more steps restricted to the coarser grid (N-scan). Errors are relative L2 norms (l2_common.l2). Missing files are skipped."""
import re, sys
from pathlib import Path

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
_cache = {}


def psi_of(key):
    if key not in _cache:
        if len(_cache) > 6:
            _cache.pop(next(iter(_cache)))
        _cache[key] = np.load(C.OUTDIR / (C.run_name(*key[:5], key[5]) + ".npz"))["psi"]
    return _cache[key]


def index():
    runs = {}
    for p in C.OUTDIR.glob("*.npz"):
        m = NAME.match(p.stem)
        if m:
            code, prob, N, steps, order, nat = m.groups()
            runs[(code, prob, int(N), int(steps), int(order), "native" if nat else "matched")] = p
    return runs


def reference(problem, N, runs, kind):
    """kind 'same': reference at the same N (analytic or ours o4 with 4x steps); 'n256': N = 256 reference restricted to N."""
    P = C.PROBLEMS[problem]
    meta, _ = C.load_ic_meta(problem, N)
    if P["analytic"]:
        return C.gauss_exact(N, float(meta["T"]), float(meta["hbt"]))
    smax = P["steps"][-1]
    if kind == "same":
        k = ("ours", problem, N, 4 * smax, 4, "matched")
    else:
        k = ("ours", problem, 256, 2 * smax, 4, "matched")
    if k not in runs:
        return None
    r = psi_of(k)
    return r if kind == "same" else C.restrict(r, N)


def md(tab):
    """Plain markdown table (no tabulate dependency)."""
    fmt = lambda v: f"{v:.3e}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in tab.itertuples(index=False)]
    return chr(10).join(lines)


def main(problems):
    runs = index()
    rows, c2c = [], []
    for problem in problems:
        P = C.PROBLEMS[problem]
        for key in sorted(k for k in runs if k[1] == problem):
            code, _, N, steps, order, mode = key
            if (code, order) not in LABEL:
                continue
            if code == "ours" and order == 4 and steps > P["steps"][-1]:
                continue                                      # the reference runs themselves
            meta, psi0 = C.load_ic_meta(problem, N)
            hbt, G, T = float(meta["hbt"]), float(meta["G"]), float(meta["T"])
            psi = psi_of(key)
            d, d0 = C.diagnostics(psi, hbt, G), C.diagnostics(psi0, hbt, G)
            enorm = d0["K"] + abs(d0["W"])
            row = dict(problem=problem, N=N, code=LABEL[(code, order)] + ("-native" if mode == "native" else ""), steps=steps, h=T / steps,
                       mass_drift=abs(d["mass"] / d0["mass"] - 1), dE_rel=abs(d["E"] - d0["E"]) / enorm)
            for kind in ("same", "n256"):
                ref = reference(problem, N, runs, kind)
                if ref is not None:
                    row[f"L2_{kind}"], row[f"L2rho_{kind}"] = C.l2(psi, ref), C.l2rho(psi, ref)
            if problem == "soliton":
                row["drift_phasefree"] = C.l2_phase_free(psi, psi0)           # stationary state: psi(T) = e^{-i w T} psi0
                row["drift_rho"] = C.l2rho(psi, psi0)
            rows.append(row)
        # code-to-code differences at identical (N, steps)
        for (code, prob, N, steps, order, mode) in sorted(k for k in runs if k[1] == problem and k[0] == "ours" and k[4] == 2):
            a = psi_of((code, prob, N, steps, 2, "matched"))
            for other in ("jaxion", "pyul"):
                k2 = (other, prob, N, steps, 2, "matched")
                if k2 in runs:
                    c2c.append(dict(problem=prob, N=N, steps=steps, h=float(C.load_ic_meta(prob, N)[0]["T"]) / steps, pair=f"ours o2 - {LABEL[(other, 2)]}",
                                    L2=C.l2(a, psi_of(k2)), L2rho=C.l2rho(a, psi_of(k2))))
            kj, kp = ("jaxion", prob, N, steps, 2, "matched"), ("pyul", prob, N, steps, 2, "matched")
            if kj in runs and kp in runs:
                c2c.append(dict(problem=prob, N=N, steps=steps, h=float(C.load_ic_meta(prob, N)[0]["T"]) / steps, pair="jaxion - PyUL",
                                L2=C.l2(psi_of(kj), psi_of(kp)), L2rho=C.l2rho(psi_of(kj), psi_of(kp))))
            kn = ("jaxion", prob, N, steps, 2, "native")
            if kn in runs:
                c2c.append(dict(problem=prob, N=N, steps=steps, h=float(C.load_ic_meta(prob, N)[0]["T"]) / steps, pair="ours o2 - jaxion(native constants)",
                                L2=C.l2(a, psi_of(kn)), L2rho=C.l2rho(a, psi_of(kn))))
    df, cc = pd.DataFrame(rows), pd.DataFrame(c2c)
    if df.empty:
        print("no results found in", C.OUTDIR)
        return
    df.to_csv(C.RES / "L2_all.csv", index=False)
    cc.to_csv(C.RES / "L2_code_to_code.csv", index=False)

    # ---- observed orders (h-scan, N = 64 and 128, error vs same-N reference) ----
    ords = []
    for (problem, N, code), g in df[df.N.isin(C.HSCAN_N)].groupby(["problem", "N", "code"]):
        if "L2_same" not in g or g["L2_same"].isna().any() or len(g) < 3 or code.endswith("native"):
            continue
        g = g.sort_values("h")
        pair, fit = C.observed_order(g["h"], g["L2_same"])
        ords.append(dict(problem=problem, N=N, code=code, n_points=len(g), h_min=g.h.min(), h_max=g.h.max(), err_at_hmin=g.L2_same.iloc[0],
                         err_at_hmax=g.L2_same.iloc[-1], pair_orders=" ".join(f"{x:.2f}" for x in pair), fit_order=fit))
    od = pd.DataFrame(ords)
    od.to_csv(C.RES / "L2_orders_h.csv", index=False)

    # ---- markdown tables ----
    with open(C.RES / "L2_tables.md", "w") as f:
        f.write("# L2 cross-code tables (auto-generated by collect_L2.py)\n\nrelative L2 of psi; 'same' = reference at the same N, 'n256' = N=256 reference restricted.\n\n")
        for title, tab in (("Observed time orders (h-scan)", od), ("Code-to-code L2", cc), ("All runs", df)):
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
            for code, g in d[(d.N == N) & ~d.code.str.endswith("native")].groupby("code"):
                if "L2_same" in g and g.L2_same.notna().any():
                    g = g.sort_values("h")
                    ax[0].loglog(g.h, g.L2_same, ls, marker="o", color=COLOR[code], label=f"{code} N={N}")
        hh = np.array(C.PROBLEMS[problem]["steps"], float)
        hh = C.PROBLEMS[problem]["T"] / hh
        for p, lab in ((2, "h^2"), (4, "h^4")):
            ax[0].loglog(hh, 0.3 * ax[0].get_ylim()[1] * (hh / hh.max()) ** p, ":", color="gray", label=lab) if ax[0].lines else None
        ax[0].set(xlabel="h [Gyr]", ylabel="relative L2 of psi vs reference", title=f"{problem}: time-step convergence")
        n = d[(d.steps == C.PROBLEMS[problem]["steps"][-1]) & ~d.code.str.endswith("native")]
        col = "L2_same" if C.PROBLEMS[problem]["analytic"] else "L2_n256"
        if col in n:
            for code, g in n.groupby("code"):
                g = g.sort_values("N")
                ax[1].semilogy(g.N, g[col].replace(0, np.nan), marker="o", color=COLOR[code], label=code)
        ax[1].set(xlabel="N", ylabel="relative L2 of psi", title=f"{problem}: resolution at the smallest h")
        c = cc[cc.problem == problem] if len(cc) else cc
        for pair, g in (c.groupby("pair") if len(c) else []):
            if "native" in pair:
                continue
            for N, ls in zip(C.HSCAN_N, ("-", "--")):
                gg = g[g.N == N].sort_values("h")
                if len(gg):
                    ax[2].loglog(gg.h, gg.L2, ls, marker="s", label=f"{pair} N={N}")
        ax[2].set(xlabel="h [Gyr]", ylabel="L2 difference of psi", title=f"{problem}: code-to-code")
        for a in ax:
            a.grid(True, which="both", alpha=0.3)
            a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(C.RES / f"L2_{problem}.png", dpi=130)
        plt.close(fig)
    print(od.to_string() if len(od) else "no h-scan complete yet")
    print(cc.groupby(["problem", "pair"]).L2.agg(["min", "max", "count"]).to_string() if len(cc) else "no code-to-code pairs yet")


if __name__ == "__main__":
    main(sys.argv[1:] or list(C.PROBLEMS))

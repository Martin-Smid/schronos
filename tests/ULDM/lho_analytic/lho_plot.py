"""Figures and tables from the results of lho_run.py.  Run: python tests/ULDM/lho_analytic/lho_plot.py <results_dir> [<figure_dir>]
Writes PNG files into <figure_dir> (default: tests/ULDM/results/lho_analytic, git-ignored) and prints the tables (markdown)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res_dir = Path(sys.argv[1])
fig_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("tests/ULDM/results/lho_analytic")
fig_dir.mkdir(parents=True, exist_ok=True)
FLOOR = 3e-11      # errors below this are round-off dominated and are left out of the slope fits


def load(d, suite):
    p = res_dir / f"lho_d{d}_{suite}.json"
    return json.load(open(p)) if p.exists() else []


def slope(h, e):
    h, e = np.asarray(h), np.asarray(e)
    ok = e > FLOOR
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(h[ok]), np.log(e[ok]), 1)[0])


dims = [d for d in (1, 2, 3) if (res_dir / f"lho_d{d}_series.npz").exists() or load(d, "hscan") or load(d, "nscan")]
for d in dims:
    # ---- time series
    z = np.load(res_dir / f"lho_d{d}_series.npz") if (res_dir / f"lho_d{d}_series.npz").exists() else None
    if z is not None:
        names = sorted({k.rsplit("_o", 1)[0] for k in z.files})
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        for name in names:
            for o, ls in ((2, "-"), (4, "--")):
                ax[0].semilogy(z[f"{name}_o{o}_t"], np.maximum(z[f"{name}_o{o}_err"], 1e-16), ls, label=f"{name} o{o}")
        ax[0].set(xlabel="t", ylabel="||psi - psi_exact||_2", title=f"{d}D: L2 error of psi vs time (4 periods)")
        ax[0].legend(fontsize=6, ncol=2)
        for name in names:
            for o, ls in ((2, "-"), (4, "--")):
                e0 = z[f"{name}_o{o}_energy"][0]
                ax[1].semilogy(z[f"{name}_o{o}_t"], np.maximum(np.abs(z[f"{name}_o{o}_energy"] - e0) / abs(e0), 1e-17), ls, label=f"{name} o{o}")
        ax[1].set(xlabel="t", ylabel="|E(t) - E(0)| / E", title="energy drift (state synchronised)")
        key = "coherent_aniso" if d > 1 else "coherent"
        for i in range(d):
            ax[2].plot(z[f"{key}_o2_t"], z[f"{key}_o2_centre"][:, i], "o", ms=3, label=f"<x{i}> code")
            ax[2].plot(z[f"{key}_o2_t"], z[f"{key}_o2_centre_exact"][:, i], "-", lw=0.8)
        ax[2].set(xlabel="t", ylabel="<x_i>", title=f"{key}: centre, code (points) vs x0 cos(w t) (lines)")
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"lho_d{d}_series.png", dpi=130)
        plt.close(fig)
        # width of the squeezed state
        fig, ax = plt.subplots(figsize=(6, 4))
        for i in range(d):
            ax.plot(z["squeezed_o2_t"], np.sqrt(z["squeezed_o2_var"][:, i]), "o", ms=3, label=f"sd x{i} code")
            ax.plot(z["squeezed_o2_t"], np.sqrt(z["squeezed_o2_var_exact"][:, i]), "-", lw=0.8)
        ax.set(xlabel="t", ylabel="sqrt(var x_i)", title=f"{d}D squeezed state: breathing at 2 omega")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"lho_d{d}_squeezed.png", dpi=130)
        plt.close(fig)

    # ---- h scan
    rows = load(d, "hscan")
    if rows:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        print(f"\n### {d}D: time-step convergence (N = {rows[0]['N']}, 2 periods; max over snapshots of the L2 error of psi)\n")
        print("| case | order | slope (fit, above round-off) | err at h = T/32 | err at h = T/128 | err at h = T/512 | E-drift at T/128 |")
        print("|---|---|---|---|---|---|---|")
        for o, a in ((2, ax[0]), (4, ax[1])):
            for name in sorted({r["case"] for r in rows}):
                sel = sorted([r for r in rows if r["case"] == name and r["order"] == o], key=lambda r: r["h"])
                h = [r["h"] for r in sel]
                e = [r["err_max"] for r in sel]
                a.loglog(h, np.maximum(e, 1e-16), "o-", ms=3, label=name)
                by = {round(2 * np.pi / r["h"]): r for r in sel}
                get = lambda m, k: f"{by[m][k]:.1e}" if m in by else "-"
                print(f"| {name} | {o} | {slope(h, e):.2f} | {get(32, 'err_max')} | {get(128, 'err_max')} | {get(512, 'err_max')} | {get(128, 'E_drift')} |")
            hh = np.array([2 * np.pi / 512, 2 * np.pi / 32])
            a.loglog(hh, 1e-4 * (hh / hh[0]) ** o * (1 if o == 2 else 1e-2), "k:", label=f"~h^{o}")
            a.set(xlabel="h", ylabel="max_t ||psi - psi_exact||_2", title=f"{d}D, order {o}")
            a.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(fig_dir / f"lho_d{d}_hscan.png", dpi=130)
        plt.close(fig)

    # ---- N scan
    rows = load(d, "nscan")
    if rows:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ns = sorted({r["N"] for r in rows})
        print(f"\n### {d}D: resolution convergence (order 4, h = T/800, 1 period, L = {rows[0].get('L', 16)}); L2 error max over snapshots\n")
        print("| case | " + " | ".join(f"N={n}" for n in ns) + " |")
        print("|---|" + "---|" * len(ns))
        for name in sorted({r["case"] for r in rows}):
            sel = sorted([r for r in rows if r["case"] == name], key=lambda r: r["N"])
            ax.semilogy([r["N"] for r in sel], np.maximum([r["err_max"] for r in sel], 1e-16), "o-", ms=3, label=name)
            by = {r["N"]: r for r in sel}
            print(f"| {name} | " + " | ".join(f"{by[n]['err_max']:.1e}" if n in by else "-" for n in ns) + " |")
        ax.set(xlabel="N (box 16)", ylabel="max_t ||psi - psi_exact||_2", title=f"{d}D: spectral convergence in N")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(fig_dir / f"lho_d{d}_nscan.png", dpi=130)
        plt.close(fig)

    # ---- series table
    rows = load(d, "series")
    if rows:
        print(f"\n### {d}D: 4 periods, N = {rows[0]['N']} (h = T/400 for order 2, T/100 for order 4)\n")
        print("| case | order | max L2 err | err at the end | centre err | width err | mass dev | E_exact | max abs(E-E_exact) | max abs(E-E0) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['case']} | {r['order']} | {r['err_max']:.1e} | {r['err_end']:.1e} | {r['centre_err']:.1e} | {r['width_err']:.1e} | "
                  f"{r['mass_dev']:.1e} | {r['E_exact']:.3f} | {r['E_err']:.1e} | {r['E_drift']:.1e} |")
        print(f"\n(advised h from Simulation_Class: {rows[0]['h_advised']:.4f}; wall time of the series suite: {sum(r['wall'] for r in rows):.0f} s)")

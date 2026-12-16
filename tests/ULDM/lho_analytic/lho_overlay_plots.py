"""Overlay figures: Schroedinger solver (dashed) against the exact linear harmonic oscillator (solid), 1D, 2D, 3D.

README
  Run from the repository root (needs a CUDA GPU, CuPy and matplotlib; local RTX 3070 is enough):
      venv/Scripts/python.exe tests/ULDM/lho_analytic/lho_overlay_plots.py [--N 48] [--dims 1 2 3]
  Runtime: about 1 min for N = 48 (9 short runs per dimension, each a few seconds). Writes 9 PNGs (dpi 150) into
  tests/ULDM/results/lho_analytic/ (git-ignored): lho_overlay_{means,profiles,orders}_d{1,2,3}.png.
  Setting: use_units=False (hbar = m = 1), use_gravity=False, static_potential V = x^2/2 (omega = 1), box L = 16 (periodic).
  Interior order-2 snapshots are stored before the closing half kick, so they are synchronised as in lho_common.analyse:
  psi -> exp(-i h V / 2) psi (order-4 snapshots are already synchronous). Snapshot folders live in a temp dir that is removed.
  States: coherent state (displaced Gaussian, x0 = (2, 1.5, 1)[:d]) and the ground state. Means: spatial mean over the grid points.
"""
import argparse
import io
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import lho_common as lc

TP = 2 * np.pi
OUT = ROOT / "tests" / "ULDM" / "results" / "lho_analytic"
COL = {"re": "#1f77b4", "im": "#d95f02", "rho": "#2ca02c", 0: "#7570b3", 1: "#a6761d", 2: "#555555",
       "o2": "#c0392b", "o4": "#1f3a5f"}
AX = "xyz"
plt.rcParams.update({"font.size": 11, "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 11, "axes.labelsize": 11, "lines.linewidth": 1.5})


def run(case, N, L, order, h, steps, save_every):
    """Run the solver (copy of lho_common.run_case) and return profiles, grid means, centres and errors vs the exact solution."""
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_vector_class import Wave_vector_class
    d = case.dim
    root = tempfile.mkdtemp(prefix="lho_overlay_")

    def potential(sim):
        return 0.5 * sum(float(w) ** 2 * g ** 2 for w, g in zip(case.omega, sim.grids))

    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            sim = Simulation_Class(dim=d, boundaries=[(-L / 2, L / 2)] * d, N=N, total_time=steps * h, h=h, order_of_evolution=order,
                                   use_gravity=False, use_units=False, static_potential=potential, output_root=root)
            sim.strict_time_step = False
            wv = Wave_vector_class(simulation=sim, packet_type="LHO", means=list(case.x0), st_deviations=list(case.s),
                                   momenta=[0] * d, spin=0, polarization_coefficients=[1.0], polarization_phases=[0.0])
            axes = lc.axes_of(sim)
            dV = float(np.prod(sim.dx))
            if case.kind == "eigen":
                psi0 = cp.asnumpy(lc.outer([cp.asarray(f[0]) for f in case.factors(axes, [0.0])]))
                wv.wave_vector[0].psi = (psi0 / np.sqrt(np.sum(np.abs(psi0) ** 2) * dV)).astype(np.complex128)
            sim.add_wave_vector(wv)
            sim.evolve(save_every=save_every, diagnostics_every=max(1, steps))
        times = np.array(sim.accessible_times, dtype=float)
        paths = list(sim.wave_values[0])
        xs = [cp.asarray(a) for a in axes]
        vpot = sum(0.5 * w ** 2 * x.reshape([N if j == i else 1 for j in range(d)]) ** 2
                   for i, (w, x) in enumerate(zip(case.omega, xs)))
        facs = case.factors(axes, times)
        S = len(times)
        mid = tuple([N // 2] * d)
        r = {"t": times, "x": axes[0], "N": N, "h": h, "order": order, "d": d,
             "prof_num": np.zeros((S, d, N), complex), "prof_ex": np.zeros((S, d, N), complex),
             "mean_num": np.zeros((S, 3)), "mean_ex": np.zeros((S, 3)), "c_num": np.zeros((S, d)), "c_ex": np.zeros((S, d)),
             "l2": np.zeros(S), "maxre": np.zeros(S)}
        for j, (t, p) in enumerate(zip(times, paths)):
            psi = cp.asarray(np.load(p))
            if order == 2 and 0 < j < S - 1:
                psi = psi * cp.exp(-0.5j * h * vpot)
            ex = lc.outer([cp.asarray(f[j]) for f in facs])
            r["l2"][j] = float(cp.sqrt(cp.sum(cp.abs(psi - ex) ** 2) * dV))
            r["maxre"][j] = float(cp.abs(psi.real - ex.real).max())
            for name, f in (("num", psi), ("ex", ex)):
                r["mean_" + name][j] = [float(cp.mean(f.real)), float(cp.mean(f.imag)), float(cp.mean(cp.abs(f) ** 2))]
                rho = cp.abs(f) ** 2
                for i in range(d):
                    idx = tuple(slice(None) if q == i else mid[q] for q in range(d))
                    r["prof_" + name][j, i] = cp.asnumpy(f[idx])
                    xi = xs[i].reshape([N if q == i else 1 for q in range(d)])
                    r["c_" + name][j, i] = float(cp.sum(rho * xi) / cp.sum(rho))
        return r
    finally:
        shutil.rmtree(root, ignore_errors=True)


def darker(c, f=0.55):
    return tuple(f * v for v in to_rgb(c))


def title(d, N, h, order, T, extra=""):
    return f"{d}D LHO, omega = 1, N = {N}, h = T_p/{TP / h:.0f}, order {order}, final time t = {T:.2f} (code units){extra}"


def fig_means(d, rm, N, L):
    """Figure 1: grid means of Re psi, Im psi, |psi|^2 and <x_i>, numerical vs exact, for both states."""
    fig, axs = plt.subplots(3, 2, figsize=(9, 9.2), gridspec_kw={"height_ratios": [3, 2, 1.6]}, constrained_layout=True)
    for col, (name, r) in enumerate(rm.items()):
        t = r["t"]
        a, b, c = axs[:, col]
        for k, key in enumerate(("re", "im", "rho")):
            a.plot(t, r["mean_ex"][:, k], color=COL[key], lw=2.6, alpha=0.85)
            a.plot(t, r["mean_num"][:, k], color=darker(COL[key]), lw=1.2, ls=(0, (3, 2)))
        for i in range(d):
            b.plot(t, r["c_ex"][:, i], color=COL[i], lw=2.6, alpha=0.85)
            b.plot(t, r["c_num"][:, i], color=darker(COL[i]), lw=1.2, ls=(0, (3, 2)))
            c.semilogy(t, np.maximum(np.abs(r["c_num"][:, i] - r["c_ex"][:, i]), 1e-17), color=COL[i], lw=1.3)
        for k, key in enumerate(("re", "im", "rho")):
            c.semilogy(t, np.maximum(np.abs(r["mean_num"][:, k] - r["mean_ex"][:, k]), 1e-17), color=COL[key], lw=1.3)
        a.set_title(f"{name} state", loc="left")
        if col == 1:
            b.sharey(axs[1, 0])
        a.set_ylabel("grid mean (code units)")
        b.set_ylabel("<x_i> (code units)")
        c.set_ylabel("|numeric - analytic| (log)")
        c.set_xlabel("t (code units)")
        c.set_ylim(1e-17, 1e-3)
        for ax in (a, b, c):
            ax.set_xlim(t[0], t[-1])
        mx = max(np.abs(r["mean_num"] - r["mean_ex"]).max(), np.abs(r["c_num"] - r["c_ex"]).max())
        c.text(0.02, 0.84, f"max difference {mx:.1e}", transform=c.transAxes, fontsize=10)
    h_ = [Line2D([], [], color=COL["re"], lw=2.5), Line2D([], [], color=COL["im"], lw=2.5), Line2D([], [], color=COL["rho"], lw=2.5)]
    lab = ["mean Re psi", "mean Im psi", "mean |psi|^2"] + [f"<{AX[i]}>" for i in range(d)]
    h_ += [Line2D([], [], color=COL[i], lw=2.5) for i in range(d)]
    h_ += [Line2D([], [], color="0.3", lw=2.6, alpha=0.85), Line2D([], [], color="0.1", lw=1.2, ls=(0, (3, 2)))]
    lab += ["analytic (solid)", "numerical (dashed)"]
    fig.legend(h_, lab, loc="outside lower center", ncol=4)
    r = next(iter(rm.values()))
    fig.suptitle(title(d, N, r["h"], r["order"], r["t"][-1]) + f"\nmean = average over the {N}^{d} grid points of the box L = {L:g}; "
                 "lower panels: |numeric - analytic| on a log axis", fontsize=10.5)
    fig.savefig(OUT / f"lho_overlay_means_d{d}.png", dpi=150)
    plt.close(fig)


def fig_profiles(d, rm, N):
    """Figure 2: Re / Im psi profiles along every axis through the centre, 17 times over one period, plus residual at t = T_p."""
    nb = d + 1
    fig = plt.figure(figsize=(9.5, 2.1 * nb * 2 + 1.6), constrained_layout=True)
    gs = fig.add_gridspec(2 * nb, 2, height_ratios=([3] * d + [1.8]) * 2)
    cmap = plt.get_cmap("viridis")
    r0 = next(iter(rm.values()))
    j1 = int(np.argmin(np.abs(r0["t"] - TP)))
    sel = np.unique(np.round(np.linspace(0, j1, 17)).astype(int))
    norm = plt.Normalize(0, r0["t"][j1])
    allax = []
    res_txt = []
    for blk, (name, r) in enumerate(rm.items()):
        x = r["x"]
        for col, (part, fn) in enumerate((("Re psi", np.real), ("Im psi", np.imag))):
            share = None
            for i in range(d):
                ax = fig.add_subplot(gs[blk * nb + i, col])
                allax.append(ax)
                for j in sel:
                    c = cmap(norm(r["t"][j]))
                    ax.plot(x, fn(r["prof_ex"][j, i]), color=c, lw=2.4, alpha=0.9)
                    ax.plot(x, fn(r["prof_num"][j, i]), color=darker(c), lw=1.0, ls=(0, (3, 2)))
                ax.set_ylabel(f"{part} along {AX[i]} (code units)", fontsize=9.5)
                ax.set_xlim(x[0], x[-1])
                ax.set_xticklabels([]) if True else None
                if i == 0:
                    ax.set_title(f"{name.split()[0]}: {part}", loc="left", fontsize=10.5)
            rax = fig.add_subplot(gs[blk * nb + d, col])
            for i in range(d):
                res = fn(r["prof_num"][j1, i] - r["prof_ex"][j1, i])
                rax.plot(x, res, color=COL[i], lw=1.3, label=f"{AX[i]} axis")
                res_txt.append(f"{name} {part} {AX[i]}: {np.abs(res).max():.1e}")
            rax.set_xlim(x[0], x[-1])
            rax.set_ylabel(f"num - ana,\nt = T_p", fontsize=9.5)
            rax.set_xlabel("coordinate x_i (code units)")
            rax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=allax, location="right", fraction=0.03, pad=0.02)
    cb.set_label("t (code units), T_p = 2 pi")
    h_ = [Line2D([], [], color="0.4", lw=2.4), Line2D([], [], color="0.15", lw=1.0, ls=(0, (3, 2)))]
    lab = ["analytic (solid)", "numerical (dashed, darker)"]
    h_ += [Line2D([], [], color=COL[i], lw=1.8) for i in range(d)]
    lab += [f"residual along {AX[i]}" for i in range(d)]
    fig.legend(h_, lab, loc="outside lower center", ncol=3)
    fig.suptitle(title(d, N, r0["h"], r0["order"], r0["t"][-1], ", profiles over t = 0 ... T_p") + "\n(residual panels: numeric - analytic at t = T_p)",
                 fontsize=10.5)
    fig.savefig(OUT / f"lho_overlay_profiles_d{d}.png", dpi=150)
    plt.close(fig)
    return res_txt


def fig_orders(d, ro, N, state):
    """Figure 3: order 2 and order 4 with the same h: final Re psi profile along x, residual, L2 error and max residual vs time."""
    fig = plt.figure(figsize=(9, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 2, 2])
    top = [fig.add_subplot(gs[0, k]) for k in range(2)]
    mid = [fig.add_subplot(gs[1, k], sharex=top[k]) for k in range(2)]
    bot = [fig.add_subplot(gs[2, k]) for k in range(2)]
    S = len(ro[2]["t"])
    jp = S // 2 + int(np.argmax(np.abs(ro[2]["prof_ex"][S // 2:, 0].real).max(axis=1)))   # later half: snapshot with the largest |Re psi|
    lim = max(np.abs(r["prof_num"][jp, 0].real - r["prof_ex"][jp, 0].real).max() for r in ro.values()) * 1.15
    for k, order in enumerate((2, 4)):
        r = ro[order]
        x = r["x"]
        key = f"o{order}"
        top[k].plot(x, r["prof_ex"][jp, 0].real, color="0.4", lw=3.0, alpha=0.8)
        top[k].plot(x, r["prof_num"][jp, 0].real, color=COL[key], lw=1.4, ls=(0, (3, 2)))
        top[k].set_title(f"order {order}", loc="left")
        top[k].set_ylabel("Re psi along x (code units)")
        res = r["prof_num"][jp, 0].real - r["prof_ex"][jp, 0].real
        mid[k].plot(x, res, color=COL[key], lw=1.4)
        mid[k].set_ylim(-lim, lim)
        mid[k].set_xlabel("x (code units)")
        mid[k].set_ylabel("numeric - analytic\n(same y range)")
        mid[k].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        mid[k].text(0.03, 0.06, f"max |res| = {np.abs(res).max():.1e}", transform=mid[k].transAxes, fontsize=10)
        top[k].tick_params(labelbottom=False)
    for order in (2, 4):
        r = ro[order]
        bot[0].semilogy(r["t"], np.maximum(r["l2"], 1e-17), color=COL[f"o{order}"], lw=1.8, label=f"order {order}")
        bot[1].semilogy(r["t"], np.maximum(r["maxre"], 1e-17), color=COL[f"o{order}"], lw=1.8)
    bot[0].set_ylabel("||psi - psi_exact||_2 (log)")
    bot[1].set_ylabel("max_x |Re psi - exact| (log)")
    for b in bot:
        b.set_xlabel("t (code units)")
    h_ = [Line2D([], [], color="0.4", lw=3.0, alpha=0.8), Line2D([], [], color="0.2", lw=1.4, ls=(0, (3, 2))),
          Line2D([], [], color=COL["o2"], lw=1.8), Line2D([], [], color=COL["o4"], lw=1.8)]
    fig.legend(h_, ["analytic (solid)", "numerical (dashed)", "order 2", "order 4"], loc="outside lower center", ncol=4)
    r2 = ro[2]
    fig.suptitle(title(d, N, r2["h"], "2 vs 4", r2["t"][-1], f", {state} state; profiles at t = {ro[2]['t'][jp]:.2f}") +
                 f"\nsame step h; max L2 error: order 2 {ro[2]['l2'].max():.1e}, order 4 {ro[4]['l2'].max():.1e}", fontsize=10.5)
    fig.savefig(OUT / f"lho_overlay_orders_d{d}.png", dpi=150)
    plt.close(fig)
    return ro[2]["l2"].max(), ro[4]["l2"].max(), ro[2]["maxre"].max(), ro[4]["maxre"].max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--dims", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    iso = (1.0, 1.0, 1.0)
    for d in a.dims:
        coh = lc.Case("coherent", d, "gauss", iso, x0=(2.0, 1.5, 1.0))
        gro = lc.Case("ground", d, "eigen", iso, n=(0, 0, 0))
        # means and profiles: order 4, h = T_p / 100, two periods, snapshot every 2 steps
        rm = {"coherent (displaced Gaussian)": run(coh, a.N, a.L, 4, TP / 100, 200, 2),
              "ground": run(gro, a.N, a.L, 4, TP / 100, 200, 2)}
        fig_means(d, rm, a.N, a.L)
        res = fig_profiles(d, rm, a.N)
        # orders: same h = T_p / 50, 1.5 periods, snapshot every 3 steps
        ro = {o: run(coh, a.N, a.L, o, TP / 50, 75, 3) for o in (2, 4)}
        m = fig_orders(d, ro, a.N, "coherent")
        print(f"d={d}: orders (h = T_p/50): max L2 err o2 {m[0]:.2e}, o4 {m[1]:.2e}; max |Re res| o2 {m[2]:.2e}, o4 {m[3]:.2e}")
        print(f"d={d}: means/profiles max L2 err (o4, h = T_p/100): " + ", ".join(f"{k.split()[0]} {v['l2'].max():.2e}" for k, v in rm.items()))
        print(f"d={d}: profile residuals at T_p: " + "; ".join(res))
        print(f"d={d}: mean-diff max: " + ", ".join(f"{k.split()[0]} {np.abs(v['mean_num'] - v['mean_ex']).max():.1e}" for k, v in rm.items()),
              flush=True)
    print(f"done in {time.time() - t0:.0f} s; figures in {OUT}")


if __name__ == "__main__":
    main()

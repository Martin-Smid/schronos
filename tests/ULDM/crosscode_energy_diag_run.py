"""Why does the logged E_total of our code (energy.csv) drift much more than the energy computed from synchronised snapshots?
Read-only study (no solver change). The logger is called after each step with psi AFTER THE DRIFT (the closing half kick of the merged
KDK scheme is applied only at the last step), K from that psi, W from rho = |psi|^2 (phi of the same rho). This script re-runs the
ICs saved by crosscode_jaxion_ours.py (N = 64) and recomputes the logged quantity offline in variants (same K, W formulas as Diagnostics):
  V1 raw     : K(psi_raw) + W(rho_raw)                       (what the logger does -> must reproduce energy.csv)
  V2 sync    : K(exp(-i phi h/2hbt) psi_raw) + W             (psi after the missing half kick = synchronised state)
  V3 antikick: K(exp(+i phi h/2hbt) psi_raw) + W             (wrong-sign half kick: shows the linear-in-h sensitivity)
  V4 stale   : K(psi_sync) + W(rho of the previous snapshot) (phi from the previous output; meaningful for save_every = 1)
Run (needs cupy), from the repository root:  python tests/ULDM/crosscode_energy_diag_run.py
Output: tests/ULDM/results/crosscode/energy_diag_<name>.npz, energy_diag_summary.txt, energy_diag.png"""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/ULDM"))

import numpy as np
import cupy as cp
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
import crosscode_jaxion_diag as dg

RES = ROOT / "tests/ULDM/results/crosscode"
IC = RES / "jaxion"
M_EV, L, N = 2.5e-22, 20.0, 64
# (name, case, h, steps, save_every = diagnostics_every)
RUNS = [("soliton_h1e-3", "soliton", 1e-3, 2000, 10), ("soliton_h5e-4", "soliton", 5e-4, 4000, 20),
        ("soliton_h2.5e-4", "soliton", 2.5e-4, 8000, 40), ("merger_h5e-4", "merger", 5e-4, 6000, 30),
        ("merger_h2.5e-4", "merger", 2.5e-4, 12000, 60),
        ("soliton_short", "soliton", 1e-3, 100, 1), ("merger_short", "merger", 5e-4, 200, 1)]


def run(name, case, h, steps, se):
    ic = np.load(IC / f"ic_{case}_N{N}.npz")
    psi0 = np.asarray(ic["psi0"], dtype=np.complex128)
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=2,
                           use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False
    hbt, G = float(sim.h_bar_tilde), float(sim.G)
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[1.0] * 3,
                                          momenta=[0, 0, 0], mass=1, omega=1, spin=0))
    sim.initialize_simulation()
    sim.wave_functions[0].psi = cp.asarray(psi0)
    sim.evolve(save_every=se, diagnostics_every=se)
    d = Path(sim.snapshot_directory)
    files = sorted(d.glob("wf_0_snapshot_at_time_*.npy"), key=lambda p: float(p.stem.split("_")[-1]))
    en = pd.read_csv(d / "energy.csv")
    nS = len(files)
    assert nS == steps // se + 1, (nS, steps // se + 1)
    t = np.array([float(p.stem.split("_")[-1]) for p in files])
    # logged values at the snapshot times
    log = np.array([en["E_total"][np.argmin(np.abs(en["time"].to_numpy() - ti))] for ti in t])
    logK = np.array([en["K_total"][np.argmin(np.abs(en["time"].to_numpy() - ti))] for ti in t])
    logW = np.array([en["W"][np.argmin(np.abs(en["time"].to_numpy() - ti))] for ti in t])
    rows = []
    rho_prev = None
    for i, p in enumerate(files):
        psi = np.load(p).astype(np.complex128)
        interior = 0 < i < nS - 1
        dgn = dg.diagnostics(psi, L, hbt, G)
        K1, W1 = dgn["K"], dgn["W"]
        psi_s = dg.half_kick(psi, L, G, hbt, h) if interior else psi
        psi_a = dg.half_kick(psi, L, G, hbt, -h) if interior else psi
        K2 = dg.diagnostics(psi_s, L, hbt, G)["K"]
        K3 = dg.diagnostics(psi_a, L, hbt, G)["K"]
        if rho_prev is None:
            W4 = W1
        else:
            W4 = 0.5 * np.sum(np.abs(psi) ** 2 * dg.potential(rho_prev, L, G)) * (L / N) ** 3
        rho_prev = np.abs(psi) ** 2
        rows.append((K1, W1, K2, K3, W4))
    K1, W1, K2, K3, W4 = np.array(rows).T
    out = dict(t=t, h=h, se=se, log=log, logK=logK, logW=logW, V1=K1 + W1, V2=K2 + W1, V3=K3 + W1, V4=K2 + W4, K1=K1, K2=K2, W1=W1)
    np.savez(RES / f"energy_diag_{name}.npz", **out)
    shutil.rmtree(d)
    return out


def drift(e):
    return np.max(np.abs(e / e[0] - 1))


def main():
    lines = []
    P = lambda s: (print(s, flush=True), lines.append(s))
    res = {}
    for name, case, h, steps, se in RUNS:
        r = run(name, case, h, steps, se)
        res[name] = r
        P(f"{name}: h={h:g} steps={steps} save_every={se}: max drift  logged {drift(r['log']):.3e} | V1 raw {drift(r['V1']):.3e} | "
          f"V2 sync {drift(r['V2']):.3e} | V3 antikick {drift(r['V3']):.3e} | V4 stale-phi {drift(r['V4']):.3e}; "
          f"max|logged - V1|/|E0| = {np.max(np.abs(r['log'] - r['V1'])) / abs(r['log'][0]):.2e}; "
          f"max|logged - V2|/|E0| = {np.max(np.abs(r['log'] - r['V2'])) / abs(r['log'][0]):.2e}; "
          f"max|logK - K1|/|E0| = {np.max(np.abs(r['logK'] - r['K1'])) / abs(r['log'][0]):.2e}, "
          f"max|logW - W1|/|E0| = {np.max(np.abs(r['logW'] - r['W1'])) / abs(r['log'][0]):.2e}")
    for case in ("soliton", "merger"):
        names = [n for n, c, *_ in RUNS if c == case and "short" not in n]
        hs = np.array([res[n]["h"] for n in names])
        dl = np.array([drift(res[n]["log"]) for n in names])
        ds = np.array([drift(res[n]["V2"]) for n in names])
        for lab, d in (("logged", dl), ("sync", ds)):
            if len(hs) > 1:
                slopes = np.log(d[1:] / d[:-1]) / np.log(hs[1:] / hs[:-1])
                P(f"{case}: drift vs h ({lab}): h = {hs.tolist()}, drift = {[f'{x:.3e}' for x in d]}, local order p (drift ~ h^p) = {np.round(slopes, 2).tolist()}")
    (RES / "energy_diag_summary.txt").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, n in zip(ax, ("soliton_h1e-3", "merger_h5e-4")):
        r = res[n]
        e0 = r["log"][0]
        for k, lab, st in (("log", "logged E_total", "-"), ("V1", "V1 raw psi (offline)", "--"), ("V2", "V2 half-kick applied", "-"), ("V3", "V3 wrong-sign kick", ":")):
            a.plot(r["t"], r[k] / e0 - 1, st, label=lab)
        a.set(xlabel="t [Gyr]", ylabel="E/E0 - 1", title=n)
        a.grid(True)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "energy_diag.png", dpi=120)


if __name__ == "__main__":
    main()

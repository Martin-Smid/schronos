"""Schroedinger-Poisson scale invariance of the soliton (consistency test, no literature reference).

The equations are invariant under x -> x/lam, M -> lam*M, t -> t/lam^2, rho -> lam^4 rho (boson mass fixed).
(1) A perturbed soliton (ground state times (1 + EPS exp(-r^2 / 2 s^2)), so it breathes) is evolved for lam = 1 and lam = 2
    (box, step and soliton mass scaled, same N, same number of steps). The rescaled curves rho_c(t) lam^-4 vs t lam^2 and
    E(t) / E(0) must coincide (same arithmetic up to round-off in the profile interpolation).
(2) Mass-radius relation: the half-density core radius of the ground-state profile scales as 1/M (M and 2M, N = 128).
Run from the repository root:  python tests/ULDM/test_soliton_scaling.py
Output: tests/ULDM/results/soliton_scaling.csv, soliton_scaling.png (git-ignored)."""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, H, STEPS, BOX = 53_090_064.0, 2.5e-22, 64, 0.01, 400, 10.0
SAVE_EVERY, EPS, SIGMA = 4, 0.2, 1.0
PROFILE = "schronos/solitons/GroundState(1).dat"
LAMS = [1.0, 2.0]

# ---- (1) scale invariance of the breathing soliton
runs = {}
for lam in LAMS:
    sim = Simulation_Class(dim=3, boundaries=[(-BOX / lam, BOX / lam)] * 3, N=N, total_time=STEPS * H / lam**2, h=H / lam**2,
                           order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=PROFILE, means=[0, 0, 0], st_deviations=[0.5] * 3,
                                          momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=lam * M_SOL))
    sim.initialize_simulation()
    wf = sim.wave_functions[0]
    r2 = sum(g**2 for g in wf.grids) * lam**2                      # r^2 in the units of the lam = 1 run
    wf.psi = cp.asarray(wf.psi) * (1.0 + EPS * cp.exp(-r2 / (2 * SIGMA**2)))
    sim.evolve(save_every=SAVE_EVERY, diagnostics_every=SAVE_EVERY)

    d = Path(sim.snapshot_directory)
    files = sorted(d.glob("wf_0_snapshot_at_time_*.npy"), key=lambda p: float(p.stem.split("_")[-1]))
    t = np.array([float(p.stem.split("_")[-1]) for p in files])
    c = N // 2
    rho_c = np.array([(np.abs(np.load(p)[c - 1:c + 1, c - 1:c + 1, c - 1:c + 1]) ** 2).mean() for p in files])  # 8 central cells
    en = pd.read_csv(d / "energy.csv")
    E = np.interp(t, en["time"], en["E_total"])
    runs[lam] = dict(t=t * lam**2, rho=rho_c / lam**4, E=E, E0=E[0])
    shutil.rmtree(d)

a, b = runs[LAMS[0]], runs[LAMS[1]]
n = min(len(a["t"]), len(b["t"]))
dt_err = np.max(np.abs(a["t"][:n] - b["t"][:n]))
d_rho = np.abs(b["rho"][:n] / a["rho"][:n] - 1)
d_E = np.abs((b["E"][:n] / b["E0"]) / (a["E"][:n] / a["E0"]) - 1)
amp = (a["rho"].max() - a["rho"].min()) / a["rho"].mean()
E_ratio = b["E0"] / a["E0"]
print(f"snapshots {n}, max time mismatch {dt_err:.2e}, breathing amplitude of rho_c {amp:.3f}")
print(f"max |rho_c ratio - 1| = {d_rho.max():.2e}, max |E/E0 ratio - 1| = {d_E.max():.2e}, E0(2)/E0(1) = {E_ratio:.6f} (lam^3 = 8)")
pd.DataFrame(dict(t_rescaled=a["t"][:n], rho_c_lam1=a["rho"][:n], rho_c_lam2=b["rho"][:n], E_lam1=a["E"][:n] / a["E0"],
                  E_lam2=b["E"][:n] / b["E0"])).to_csv(OUT / "soliton_scaling.csv", index=False)

# ---- (2) mass-radius relation: half-density radius of the initial profile for M and 2M
def core_radius(mass):
    sim = Simulation_Class(dim=3, boundaries=[(-BOX / 2, BOX / 2)] * 3, N=128, total_time=H, h=H, order_of_evolution=2,
                           use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    wf = Wave_vector_class(simulation=sim, packet_type=PROFILE, means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
                           mass=1, omega=1, spin=0, desired_soliton_mass=mass).wave_vector[0]
    r_sorted, rho_sorted = wf._sorted_cells()
    edges = np.arange(0, 3.0, wf.dx[0] / 4)                         # radial bins; rho(r) is smooth and spherical
    idx = np.digitize(r_sorted, edges)
    rb = np.array([r_sorted[idx == i].mean() for i in range(1, len(edges)) if np.any(idx == i)])
    rhob = np.array([rho_sorted[idx == i].mean() for i in range(1, len(edges)) if np.any(idx == i)])
    return float(np.interp(-rhob.max() / 2, -rhob, rb))             # rho decreases with r: interpolate the crossing

r1, r2_ = core_radius(M_SOL), core_radius(2 * M_SOL)
mr_err = abs(r1 / r2_ / 2 - 1)
print(f"half-density radius: r(M) = {r1:.4f} kpc, r(2M) = {r2_:.4f} kpc, r(M)/r(2M) = {r1 / r2_:.4f} (expected 2), deviation {mr_err:.2e}")

# ---- plot
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for lam in LAMS:
    ax[0, 0].plot(runs[lam]["t"], runs[lam]["rho"], label=f"lam = {lam:g}", ls="-" if lam == 1 else "--")
    ax[0, 1].plot(runs[lam]["t"], runs[lam]["E"] / runs[lam]["E0"], label=f"lam = {lam:g}", ls="-" if lam == 1 else "--")
ax[0, 0].set(xlabel="t lam^2 [Gyr]", ylabel="rho_c / lam^4 [Msun/kpc^3]", title="Central density, rescaled")
ax[0, 1].set(xlabel="t lam^2 [Gyr]", ylabel="E / E(0)", title="Energy, rescaled")
ax[1, 0].semilogy(a["t"][:n], d_rho + 1e-18)
ax[1, 0].set(xlabel="t lam^2 [Gyr]", ylabel="|rho_c(2) / rho_c(1) - 1|", title="Difference of central density")
ax[1, 1].semilogy(a["t"][:n], d_E + 1e-18)
ax[1, 1].set(xlabel="t lam^2 [Gyr]", ylabel="|E/E0 (2) / E/E0 (1) - 1|", title="Difference of energy")
for x in ax.flat:
    x.grid(True)
for x in ax[0]:
    x.legend()
fig.tight_layout()
fig.savefig(OUT / "soliton_scaling.png", dpi=150)

assert amp > 0.05, "the perturbed soliton does not breathe"
assert d_rho.max() < 1e-6, d_rho.max()
assert d_E.max() < 1e-6, d_E.max()
assert abs(E_ratio / 8 - 1) < 1e-3, E_ratio
assert mr_err < 1e-2, mr_err
print("PASS")

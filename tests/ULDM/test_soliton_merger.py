"""Merger of two equal solitons: conservation / sanity test (NO literature reference exists in the repository for this setup).

Two ground-state solitons (mass M_SOL each) start at x = -+X0 with small opposite velocities +-V0 towards each other
(set through the momenta argument of Wave_vector_class, which is a velocity in kpc/Gyr). They are added as two
Wave_vector_class objects of spin 0, which the code sums into one field; the initial overlap of the two profiles at the
separation 2 X0 is negligible (tails of a soliton fall off steeply), so the sum equals the superposition.
Checks: total mass conserved (1e-6), total momentum stays ~0, total energy drift < 1e-2,
the objects merge (peak density after the merger is larger than that of one soliton).
Run from the repository root:  python tests/ULDM/test_soliton_merger.py
Output: tests/ULDM/results/soliton_merger.csv, soliton_merger.png (git-ignored)."""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, BOX, H, STEPS, SAVE_EVERY = 53_090_064.0, 2.5e-22, 64, 10.0, 0.0005, 10000, 200
X0, V0 = 3.0, 5.0                                  # half separation [kpc], approach speed of each soliton [kpc/Gyr]
PROFILE = "schronos/solitons/GroundState(1).dat"

sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=STEPS * H, h=H, order_of_evolution=2,
                       use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
sim.strict_time_step = False
hbt = sim.h_bar_tilde
for sign in (-1, 1):                               # soliton at -X0 moves in +x, soliton at +X0 in -x
    wv = Wave_vector_class(simulation=sim, packet_type=PROFILE, means=[sign * X0, 0, 0], st_deviations=[0.5] * 3,
                           momenta=[-sign * V0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=M_SOL)
    sim.add_wave_vector(wv)
sim.evolve(save_every=SAVE_EVERY, diagnostics_every=SAVE_EVERY)

# ---- measure from the snapshots (psi) and energy.csv
d = Path(sim.snapshot_directory)
files = sorted(d.glob("wf_0_snapshot_at_time_*.npy"), key=lambda p: float(p.stem.split("_")[-1]))
dV = float(np.prod(sim.dx))
kx = 2 * np.pi * np.fft.fftfreq(N, d=float(sim.dx[0]))
X = cp.asnumpy(sim.grids[0])
rows, slices = [], {}
for p in files:
    t = float(p.stem.split("_")[-1])
    psi = np.load(p)
    rho = np.abs(psi) ** 2
    mass = rho.sum() * dV
    grad_x = np.fft.ifftn(1j * kx[:, None, None] * np.fft.fftn(psi))
    px = hbt * np.sum(np.imag(np.conj(psi) * grad_x)) * dV
    rows.append(dict(time=t, mass=mass, px=px, x_com=np.sum(X * rho) * dV / mass, rho_max=rho.max()))
    slices[t] = rho[:, :, N // 2]
df = pd.DataFrame(rows)
en = pd.read_csv(d / "energy.csv")
df["E_total"] = np.interp(df["time"], en["time"], en["E_total"])
shutil.rmtree(d)
df.to_csv(OUT / "soliton_merger.csv", index=False)

mass_err = np.max(np.abs(df["mass"] / df["mass"][0] - 1))
p_scale = 2 * M_SOL * V0                           # total |momentum| of the two solitons taken separately
p_max = np.max(np.abs(df["px"])) / p_scale
com_max = np.max(np.abs(df["x_com"]))
e_drift = np.max(np.abs(df["E_total"] / df["E_total"][0] - 1))
rho_single = df["rho_max"][0]                      # initial peak = peak of one soliton (the profiles do not overlap)
rho_after = df["rho_max"][df["time"] > 0.5 * STEPS * H].max()
t_merge = df["time"][df["rho_max"] > 1.5 * rho_single].min()
print(f"mass: max |M/M0 - 1| = {mass_err:.2e}")
print(f"momentum: max |P_x| / (2 M V0) = {p_max:.2e}, max |x_com| = {com_max:.3f} kpc (informative: mass leaving the periodic box biases it)")
print(f"energy: max |E/E0 - 1| = {e_drift:.2e}")
print(f"peak density: single {rho_single:.3e}, max after t = {0.5 * STEPS * H:g} Gyr {rho_after:.3e} "
      f"(ratio {rho_after / rho_single:.2f}), first exceeds 1.5x single at t = {t_merge:.2f} Gyr")

# ---- plots
times = np.array(sorted(slices))
snap_t = [times[np.argmin(np.abs(times - t))] for t in (0, 0.25, 0.5, 1.0) * np.array(STEPS * H)]
fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 4)
vmax = max(s.max() for s in slices.values())
for i, t in enumerate(snap_t):
    a = fig.add_subplot(gs[0, i])
    im = a.imshow(slices[t].T, origin="lower", extent=[-BOX, BOX, -BOX, BOX], norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax))
    a.set(title=f"t = {t:.2f} Gyr", xlabel="x [kpc]", ylabel="y [kpc]")
fig.colorbar(im, ax=fig.axes, label="rho [Msun/kpc^3]", shrink=0.8)
a = fig.add_subplot(gs[1, :2])
a.semilogy(df["time"], df["rho_max"], label="merged system")
a.axhline(rho_single, color="k", ls="--", label="single soliton")
a.set(xlabel="t [Gyr]", ylabel="peak density [Msun/kpc^3]", title="Peak density")
a.legend()
a = fig.add_subplot(gs[1, 2:])
a.plot(df["time"], df["E_total"] / df["E_total"][0] - 1)
a.set(xlabel="t [Gyr]", ylabel="E / E0 - 1", title="Energy drift")
for a in fig.axes[-2:]:
    a.grid(True)
fig.savefig(OUT / "soliton_merger.png", dpi=130, bbox_inches="tight")

assert mass_err < 1e-6, mass_err
assert p_max < 1e-2, p_max
assert e_drift < 1e-2, e_drift
assert rho_after > rho_single, (rho_after, rho_single)
print("PASS")

"""Galilean invariance: a free soliton with momentum p (Wave_vector_class momenta=[p,0,0], p = velocity in kpc/Gyr since the code
uses hbar_tilde = hbar/m) must move with v = p, keep its mass and its shape (peak density, rms radius) compared with the unboosted run.
p = 2 pi hbar_tilde / L, so that exp(i p x / hbar_tilde) is periodic in the box (no phase jump at the edge).
Run from the repository root:  python tests/ULDM/test_soliton_boost.py
Output: tests/ULDM/results/soliton_boost.csv, soliton_boost.png (git-ignored)."""
import glob, os, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from schronos.DressedSoliton import solve_physical, write_profile, hbar_tilde
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, L, H, STEPS, SAVE = 53_090_064.0, 2.5e-22, 64, 20.0, 0.001, 1000, 50
P = 2 * np.pi * hbar_tilde(M_EV) / L                # velocity [kpc/Gyr]
t0 = time.time()

profile = solve_physical(M_EV, 0.0, M_SOL)
write_profile(str(OUT / "profile_M_bh_0.dat"), profile)
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
dV = (L / N) ** 3


def run(p):
    """Evolve the soliton with momentum p along x; returns a table of time, mass, x_com, peak density, rms radius about the COM."""
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=STEPS * H, h=H,
                           order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    wave_vector = Wave_vector_class(simulation=sim, packet_type=str(OUT / "profile_M_bh_0.dat"),
                                    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[p, 0, 0],
                                    mass=1, omega=1, spin=0, desired_soliton_mass=profile["mass"])
    sim.add_wave_vector(wave_vector)
    sim.evolve(save_every=SAVE, diagnostics_every=SAVE)
    files = glob.glob(str(Path(sim.snapshot_directory) / "wf_0_snapshot_at_time_*.npy"))
    snaps = sorted((float(re.search(r"time_([0-9.]+)\.npy", f).group(1)), f) for f in files)
    rows = []
    for t, f in snaps:
        psi = np.load(f).astype(np.complex128)
        rho = np.abs(psi) ** 2
        m = rho.sum() * dV
        xc, yc, zc = (np.sum(g * rho) * dV / m for g in (X, Y, Z))      # the soliton stays far from the edges: no wrap-around
        r2 = np.sum(((X - xc) ** 2 + (Y - yc) ** 2 + (Z - zc) ** 2) * rho) * dV / m
        # peak density = |psi|^2 at the COM by spectral interpolation (the grid maximum depends on where the core sits relative to the cells)
        ph = [np.exp(1j * 2 * np.pi * np.fft.fftfreq(N, d=1.0 / N) / L * (c + L / 2)) for c in (xc, yc, zc)]
        peak = np.abs(np.einsum("ijk,i,j,k", np.fft.fftn(psi), *ph) / N ** 3) ** 2
        rows.append((t, m, xc, peak, np.sqrt(r2)))
    shutil.rmtree(sim.snapshot_directory)
    return pd.DataFrame(rows, columns=["time", "mass", "x_com", "rho_peak", "r_rms"])


rest, boost = run(0.0), run(P)
df = boost.merge(rest, on="time", suffixes=("_boost", "_rest"))
df.to_csv(OUT / "soliton_boost.csv", index=False)

t = df["time"].to_numpy()
x_an = df["x_com_boost"][0] + P * t
speed = np.polyfit(t, df["x_com_boost"], 1)[0]
err_x = np.abs(df["x_com_boost"] - x_an).max()
dm = max(np.ptp(df["mass_boost"]) / df["mass_boost"][0], np.ptp(df["mass_rest"]) / df["mass_rest"][0])
d_peak = np.abs(df["rho_peak_boost"] / df["rho_peak_rest"] - 1).max()
d_rms = np.abs(df["r_rms_boost"] / df["r_rms_rest"] - 1).max()
print(f"p = v = {P:.5f} kpc/Gyr, travelled {P * t[-1]:.3f} kpc, rms radius {df['r_rms_rest'][0]:.3f} kpc, x_com(1 Gyr) = {df['x_com_boost'].iloc[-1]:.4f}")
print(f"fitted speed {speed:.5f} ({speed / P - 1:+.2e} relative), max |x_com - analytic| {err_x:.2e} kpc, unboosted drift of x_com "
      f"{np.abs(df['x_com_rest']).max():.2e} kpc")
print(f"mass variation (max-min)/m: {dm:.2e}; peak density boost/rest max deviation {d_peak:.2e}; rms radius {d_rms:.2e}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(t, df["x_com_boost"], "o", ms=4, label="boosted")
ax[0].plot(t, df["x_com_rest"], "s", ms=4, label="unboosted")
ax[0].plot(t, x_an, "k--", label=f"x0 + p t, p = {P:.3f}")
ax[0].set(xlabel="t [Gyr]", ylabel="x_com [kpc]", title="Centre of mass")
ax[1].plot(t, df["rho_peak_boost"], "o-", ms=4, label="boosted")
ax[1].plot(t, df["rho_peak_rest"], "s--", ms=4, label="unboosted")
ax[1].set(xlabel="t [Gyr]", ylabel="peak density [Msun/kpc^3]", title="Peak density")
ax[2].plot(t, df["r_rms_boost"], "o-", ms=4, label="boosted")
ax[2].plot(t, df["r_rms_rest"], "s--", ms=4, label="unboosted")
ax[2].set(xlabel="t [Gyr]", ylabel="rms radius [kpc]", title="RMS radius about the COM")
for a in ax:
    a.grid(True); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "soliton_boost.png", dpi=150)

print(f"runtime {time.time() - t0:.0f} s")
assert abs(speed / P - 1) < 1e-2, "centre of mass does not move with v = p"
assert err_x < 0.02, "x_com deviates from the analytic line"
assert dm < 1e-12, "mass not conserved to 1e-12"
assert d_peak < 5e-3 and d_rms < 5e-3, "soliton shape changed by the boost"
print("PASS")

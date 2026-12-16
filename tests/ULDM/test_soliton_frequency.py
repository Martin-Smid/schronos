"""Stationary soliton: psi(x,t) = psi0(x) exp(-i omega t). Compares the measured phase rotation rate with the eigenvalue omega
of the profile file. Units: the profile file omega is in 1/kpc^2 (equation 1/2 Phi'' = (U - omega) Phi), the code time is Gyr,
so the phase rate is omega_phys = hbar_tilde * omega [rad/Gyr] (hbar_tilde = hbar/m [kpc^2/Gyr]).
The periodic Poisson solver has a zero-mean potential, the isolated profile has U(inf) = 0, so the measured rate differs from
hbar_tilde * omega_file. Analytic prediction used here: first-order perturbation, omega_box = omega_file + <U_box - U_iso>_(Phi^2),
with U_box from an FFT Poisson solve of the profile density on the grid (zero mean) and U_iso from the file (-m/r outside it).
Run from the repository root:  python tests/ULDM/test_soliton_frequency.py
Output: tests/ULDM/results/soliton_frequency.csv, soliton_frequency.png (git-ignored)."""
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
M_SOL, M_EV, N, H, STEPS, SAVE = 53_090_064.0, 2.5e-22, 64, 0.001, 1000, 50
t0 = time.time()

# free soliton as a profile file
profile = solve_physical(M_EV, 0.0, M_SOL)
write_profile(str(OUT / "profile_M_bh_0.dat"), profile)
omega_file = profile["omega"]                       # [1/kpc^2]
omega_phys = hbar_tilde(M_EV) * omega_file          # [rad/Gyr], psi ~ exp(-i omega t) -> phase slope = -omega_phys... sign checked below

# first-order shift of the eigenvalue caused by the periodic (zero-mean) potential
x = np.linspace(-10, 10, N, endpoint=False)
R = np.sqrt(sum(g ** 2 for g in np.meshgrid(x, x, x, indexing="ij")))
r_p = profile["r"]
U_iso = np.where(R > r_p[-1], profile["U"][-1] * r_p[-1] / np.maximum(R, 1e-9), np.interp(R, r_p, profile["U"]))
Phi2 = np.interp(R, r_p, profile["phi"]) ** 2
k = 2 * np.pi * np.fft.fftfreq(N, d=x[1] - x[0])
K2 = sum(g ** 2 for g in np.meshgrid(k, k, k, indexing="ij")); K2[0, 0, 0] = 1
rho_k = np.fft.fftn(Phi2); rho_k[0, 0, 0] = 0
U_box = np.fft.ifftn(-4 * np.pi * rho_k / K2).real
shift = np.sum(Phi2 * (U_box - U_iso)) / np.sum(Phi2)
omega_phys_file = omega_phys
omega_phys = hbar_tilde(M_EV) * (omega_file + shift)
print(f"hbar_tilde = {hbar_tilde(M_EV):.5f} kpc^2/Gyr, omega_file = {omega_file:.6f} 1/kpc^2 (hbar_tilde*omega = {omega_phys_file:.5f} rad/Gyr), "
      f"periodic-box shift {shift:+.5f} 1/kpc^2 -> predicted omega = {omega_phys:.5f} rad/Gyr")

sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=N, total_time=STEPS * H, h=H,
                       order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
wave_vector = Wave_vector_class(simulation=sim, packet_type=str(OUT / "profile_M_bh_0.dat"),
                                means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
                                mass=1, omega=1, spin=0, desired_soliton_mass=profile["mass"])
sim.add_wave_vector(wave_vector)
sim.evolve(save_every=SAVE, diagnostics_every=SAVE)

# read the snapshots: overlap phase (density-weighted) and central-cell phase
files = glob.glob(str(Path(sim.snapshot_directory) / "wf_0_snapshot_at_time_*.npy"))
snaps = sorted((float(re.search(r"time_([0-9.]+)\.npy", f).group(1)), f) for f in files)
psi0 = np.load(snaps[0][1]).astype(np.complex128)
c = N // 2                                          # x = 0 is the cell N/2 (grid is linspace(-10, 10, N, endpoint=False))
rows = []
for t, f in snaps:
    psi = np.load(f).astype(np.complex128)
    rows.append((t, np.angle(np.sum(np.conj(psi0) * psi)), np.angle(psi[c, c, c] / psi0[c, c, c])))
shutil.rmtree(sim.snapshot_directory)
df = pd.DataFrame(rows, columns=["time", "phase_overlap", "phase_center"])
df["phase_overlap"] = np.unwrap(df["phase_overlap"])
df["phase_center"] = np.unwrap(df["phase_center"])
df.to_csv(OUT / "soliton_frequency.csv", index=False)

t = df["time"].to_numpy()
fit = {}
for key in ("phase_overlap", "phase_center"):
    slope, icpt = np.polyfit(t, df[key], 1)
    fit[key] = (slope, icpt, df[key] - (slope * t + icpt))
    print(f"{key}: fitted rate {slope:.5f} rad/Gyr (psi ~ exp(+i*rate*t)), analytic -hbar_tilde*omega = {-omega_phys:.5f}, "
          f"diff {slope + omega_phys:+.5f} ({(slope + omega_phys) / omega_phys:+.3%}), max residual {np.abs(fit[key][2]).max():.2e} rad")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, col in (("phase_overlap", "C0"), ("phase_center", "C1")):
    ax[0].plot(t, df[key], "o", ms=4, color=col, label=key)
    ax[0].plot(t, fit[key][0] * t + fit[key][1], "-", color=col, lw=0.8)
    ax[1].plot(t, fit[key][2], "o-", ms=3, color=col, label=key)
ax[0].plot(t, -omega_phys * t, "k--", label=f"analytic -hbar_tilde*omega = {-omega_phys:.3f}")
ax[0].set(xlabel="t [Gyr]", ylabel="phase [rad]", title="Phase of psi vs time (lines: linear fits)")
ax[1].set(xlabel="t [Gyr]", ylabel="residual of linear fit [rad]", title="Fit residual")
for a in ax:
    a.grid(True); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "soliton_frequency.png", dpi=150)

rate = fit["phase_overlap"][0]
rel = abs(rate + omega_phys) / abs(omega_phys)
print(f"raw file omega alone would be off by {abs(rate + omega_phys_file) / abs(omega_phys_file):.1%}; relative difference to the prediction: {rel:.3e}; runtime {time.time() - t0:.0f} s")
assert np.abs(fit["phase_overlap"][2]).max() < 0.05, "phase is not linear in time"
assert rel < 0.01, "phase rate disagrees with the predicted omega (profile omega + periodic-box shift)"
print("PASS")

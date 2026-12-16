"""Test: massless test particles on circular and eccentric orbits inside a free soliton (coupled psi + N-body).
Run from the repository root:  python tests/ULDM/test_particle_orbit_in_soliton.py
Output: tests/ULDM/results/orbit_in_soliton.csv, orbit_in_soliton.png (git-ignored).

Set-up
    A free soliton (M_bh = 0, 5.3e7 Msun, m = 2.5e-22 eV, N = 64, box +-10 kpc) hosts four test particles of 1 Msun each
    (negligible, they do not pull the soliton). Three start on circular orbits at 1, 2 and 3 r_c (r_c = half-density
    radius), the fourth at 2 r_c with half the circular speed (eccentric orbit). All are in the x-y plane.
Reference (independent of the code's grid)
    The enclosed mass M(<r) is integrated from the radial profile file (rho = hbar_tilde^2 / G phi^2). The periodic Poisson
    solver removes the mean density, which adds the outward acceleration +(4 pi / 3) G rho_mean r (rho_mean = M / L^3, the same
    term as in tests/sink/test_sink_binary_kepler.py). So a(r) = -G M(<r) / r^2 + (4 pi / 3) G rho_mean r. The circular speed
    is v = sqrt(r |a|). The soliton breathes by ~0.5 % on the grid, which the static reference ignores.
Checks (circular orbits): radius drift, angular frequency vs sqrt(|a| / r), angular momentum, energy in the analytic potential.
Check (eccentric orbit): pericentre / apocentre and r(t) against a scipy DOP853 orbit in the same static potential."""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from schronos.DressedSoliton import G, hbar_tilde, solve_physical, write_profile
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, BOX, H, T_END = 53_090_064.0, 2.5e-22, 64, 10.0, 0.001, 4.0
RADII = [1.0, 2.0, 3.0, 2.0]                 # in units of r_c; the last one is the eccentric orbit
SPEED = [1.0, 1.0, 1.0, 0.5]                 # fraction of the circular speed
PHASE = np.deg2rad([0.0, 90.0, 180.0, 270.0])
NAMES = ["circ 1 r_c", "circ 2 r_c", "circ 3 r_c", "ecc 2 r_c, v/2"]

# --- soliton profile (free, M_bh = 0) and the analytic reference potential from the profile file ---
profile = solve_physical(M_EV, 0.0, M_SOL)
write_profile(str(OUT / "profile_orbit_test.dat"), profile)
r_f, phi_f = np.loadtxt(OUT / "profile_orbit_test.dat", comments="#", usecols=(0, 1)).T
rho_f = hbar_tilde(M_EV) ** 2 / G * phi_f ** 2
shell = 0.5 * (4 * np.pi * r_f[1:] ** 2 * rho_f[1:] + 4 * np.pi * r_f[:-1] ** 2 * rho_f[:-1]) * np.diff(r_f)
m_enc = np.concatenate([[0.0], np.cumsum(shell)])                     # M(<r) [Msun]
r_core = r_f[np.argmax(rho_f < 0.5 * rho_f[0])]                       # half-density radius [kpc]
rho_mean = m_enc[-1] / (2 * BOX) ** 3
M_of_r = CubicSpline(r_f, m_enc)


def accel(r):
    """Inward acceleration magnitude (positive = towards the centre) at radius r: soliton minus the mean-density term."""
    return G * M_of_r(r) / r ** 2 - 4 * np.pi / 3 * G * rho_mean * r


r_grid = np.linspace(1e-3, 4.0, 4000)
a_grid = accel(r_grid)
phi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (a_grid[1:] + a_grid[:-1]) * np.diff(r_grid))])   # Phi(r) - Phi(0)
potential = lambda r: np.interp(r, r_grid, phi_grid)

radius0 = np.array(RADII) * r_core
v_circ = np.sqrt(radius0 * accel(radius0))
v_circ_newton = np.sqrt(G * M_of_r(radius0) / radius0)
omega_an = np.sqrt(accel(radius0) / radius0)
print(f"r_c = {r_core:.4f} kpc, M(file) = {m_enc[-1]:.6e}, rho_mean = {rho_mean:.1f} Msun/kpc^3")
print("radius [kpc]:", np.round(radius0, 4), " v_circ [kpc/Gyr]:", np.round(v_circ, 3),
      " mean-density term changes v by:", np.round(v_circ / v_circ_newton - 1, 4), " periods [Gyr]:", np.round(2 * np.pi / omega_an, 3))

# --- simulation: soliton + 4 test particles ---
sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=T_END, h=H, order_of_evolution=2,
                       use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False, save_max_vals=False)
sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=str(OUT / "profile_orbit_test.dat"), means=[0, 0, 0],
                                      st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                      desired_soliton_mass=profile["mass"]))
tracers = Baryons(simulation=sim, N_particles=4, total_mass=4.0, init_profile="uniform")   # 1 Msun each; positions overwritten below
sim.add_baryons(tracers)
sim.initialize_simulation()
grid_mass = float((abs(sim.wave_functions[0].psi) ** 2).sum() * sim.dV)
print(f"soliton mass on the grid {grid_mass:.6e} (profile file {m_enc[-1]:.6e})")

speed = v_circ * np.array(SPEED)
tracers.positions = cp.asarray(np.stack([radius0 * np.cos(PHASE), radius0 * np.sin(PHASE), np.zeros(4)], axis=1))
tracers.velocities = cp.asarray(np.stack([-speed * np.sin(PHASE), speed * np.cos(PHASE), np.zeros(4)], axis=1))
tracers.invalidate_density_cache()

# record positions and velocities after every step (wrap of the evolution step)
record = [(cp.asnumpy(tracers.positions).copy(), cp.asnumpy(tracers.velocities).copy())]
original_step = sim.evolution._perform_evolution_step


def recorded_step(wave_functions, total_density, step, save_step):
    result = original_step(wave_functions, total_density, step, save_step)
    record.append((cp.asnumpy(tracers.positions).copy(), cp.asnumpy(tracers.velocities).copy()))
    return result


sim.evolution._perform_evolution_step = recorded_step
sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
pos = np.array([p for p, _ in record])                                # (steps + 1, 4, 3)
vel = np.array([v for _, v in record])
t = np.arange(len(pos)) * H
print(f"{len(pos) - 1} steps recorded")

# --- analysis ---
r = np.linalg.norm(pos[:, :, :2], axis=2)
L = pos[:, :, 0] * vel[:, :, 1] - pos[:, :, 1] * vel[:, :, 0]         # specific angular momentum (z)
E = 0.5 * (vel ** 2).sum(axis=2) + potential(r)                       # specific energy in the analytic potential
theta = np.unwrap(np.arctan2(pos[:, :, 1], pos[:, :, 0]), axis=0)
drift = np.abs(r / radius0 - 1).max(axis=0)
omega_sim = np.array([np.polyfit(t, theta[:, i], 1)[0] for i in range(4)])
omega_err = np.abs(omega_sim / omega_an - 1)
dL = np.abs(L / L[0] - 1).max(axis=0)
dE = np.abs((E - E[0]) / E[0]).max(axis=0)

# eccentric orbit: the same static potential integrated with scipy
def rhs(_, y):
    rr = np.hypot(y[0], y[1])
    return [y[2], y[3], -accel(rr) * y[0] / rr, -accel(rr) * y[1] / rr]


y0 = [pos[0, 3, 0], pos[0, 3, 1], vel[0, 3, 0], vel[0, 3, 1]]
ref = solve_ivp(rhs, (0, t[-1]), y0, t_eval=t, method="DOP853", rtol=1e-11, atol=1e-12)
r_ref = np.hypot(ref.y[0], ref.y[1])
peri_err, apo_err = r[:, 3].min() / r_ref.min() - 1, r[:, 3].max() / r_ref.max() - 1
first = t <= 0.8                                                      # ~1 radial period; later the phase error (omega ~1-2 %) dominates
r_err_ecc = np.abs(r[first, 3] - r_ref[first]).max() / radius0[3]
print(f"{'orbit':>16} {'r drift':>9} {'omega err':>10} {'dL/L':>9} {'dE/E':>9}")
for i in range(4):
    print(f"{NAMES[i]:>16} {drift[i]:9.2e} {omega_err[i]:10.2e} {dL[i]:9.2e} {dE[i]:9.2e}")
print(f"eccentric: pericentre sim {r[:, 3].min():.4f} ref {r_ref.min():.4f} ({peri_err:+.2e}), apocentre sim {r[:, 3].max():.4f} "
      f"ref {r_ref.max():.4f} ({apo_err:+.2e}), max|r - r_ref| / r0 in the first 0.8 Gyr = {r_err_ecc:.2e}")

# --- output ---
cols = {"time": t}
for i in range(4):
    cols.update({f"x{i}": pos[:, i, 0], f"y{i}": pos[:, i, 1], f"r{i}": r[:, i], f"L{i}": L[:, i], f"E{i}": E[:, i]})
cols["r_ref_ecc"] = r_ref
pd.DataFrame(cols).to_csv(OUT / "orbit_in_soliton.csv", index=False)
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ang = np.linspace(0, 2 * np.pi, 400)
for i in range(4):
    ax[0, 0].plot(pos[:, i, 0], pos[:, i, 1], lw=0.7, label=NAMES[i])
    ax[0, 1].plot(t, r[:, i] / radius0[i], label=NAMES[i])
    ax[1, 0].plot(t, L[:, i] / L[0, i] - 1)
    ax[1, 1].plot(t, (E[:, i] - E[0, i]) / E[0, i])
ax[0, 0].plot(ref.y[0], ref.y[1], "k--", lw=0.6, label="scipy, eccentric")
ax[0, 1].plot(t, r_ref / radius0[3], "k--", lw=0.6)
ax[0, 0].set(xlabel="x [kpc]", ylabel="y [kpc]", title="Orbits", aspect="equal")
ax[0, 1].set(xlabel="t [Gyr]", ylabel="r / r0", title="Radius (dashed: scipy, eccentric)")
ax[1, 0].set(xlabel="t [Gyr]", ylabel="L / L0 - 1", title="Specific angular momentum")
ax[1, 1].set(xlabel="t [Gyr]", ylabel="(E - E0) / E0", title="Energy in the analytic potential")
ax[0, 0].legend(fontsize=7)
for a in ax.ravel():
    a.grid(True)
fig.tight_layout()
fig.savefig(OUT / "orbit_in_soliton.png", dpi=130)
if getattr(sim, "snapshot_directory", None) and Path(sim.snapshot_directory).exists():
    shutil.rmtree(sim.snapshot_directory)

# --- asserts: thresholds ~3x the measured values (A100 run; N = 64, dx = 0.31 kpc, so r_c is only 2.2 cells) ---
# Measured circular 1 / 2 / 3 r_c: r drift 2.5e-2 / 1.1e-2 / 2.8e-3, omega error 2.3e-2 / 1.1e-2 / 2.8e-3,
#   dL/L 2.7e-3 / 5.8e-4 / 2.8e-4, dE/E 3.1e-3 / 4.6e-4 / 1.3e-4.
# Measured eccentric (max|r - r_ref|/r0 in the first 0.8 Gyr 3.2e-2; pericentre 0.52 kpc = 1.7 cells): pericentre +1.7e-2, apocentre +1.0e-3, dL/L 7.4e-2 (grows secularly: the
#   force on the grid is not spherical at ~1-2 cells), dE/E 2.0e-2 (dips at pericentre: the grid potential is smoother than the analytic one).
MAX_DRIFT, MAX_OMEGA, MAX_DL, MAX_DE = 7.5e-2, 7e-2, 8e-3, 1e-2
MAX_DL_ECC, MAX_DE_ECC, MAX_APSIS, MAX_R_ECC = 0.25, 6e-2, 5e-2, 0.1
assert (drift[:3] < MAX_DRIFT).all(), drift
assert (omega_err[:3] < MAX_OMEGA).all(), omega_err
assert (dL[:3] < MAX_DL).all(), dL
assert (dE[:3] < MAX_DE).all(), dE
assert dL[3] < MAX_DL_ECC and dE[3] < MAX_DE_ECC, (dL[3], dE[3])
assert max(abs(peri_err), abs(apo_err)) < MAX_APSIS, (peri_err, apo_err)
assert r_err_ecc < MAX_R_ECC, r_err_ecc
print("PASS")

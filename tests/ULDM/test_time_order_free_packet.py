"""Time integrator tests (gravity-based parts use real Simulation_Class.evolve).
Run from the repository root:  python tests/ULDM/test_time_order_free_packet.py
(a) Free Gaussian packet (gravity off): |psi|^2 after T vs the exact spreading, moving Gaussian. Split-step is exact for a free
    packet, so the error must be at the spectral / round-off level. Conventions: psi_0 = prod_d exp(-x_d^2 / (2 s^2)) / (sqrt(2 pi) s),
    i hbar_tilde dpsi/dt = -(hbar_tilde^2 / 2) lap psi, momenta = velocity (phase exp(i p x / hbar_tilde)), so
    psi(x, t) ~ exp(-(x - p t)^2 / (2 (s^2 + i hbar_tilde t))) / sqrt(s^2 + i hbar_tilde t) per dimension.
(b) Order of the time integrator (orders 2, 4, 6, gravity on): large-amplitude quantum-Jeans mode (no analytic solution), self-convergence
    against a reference run of order 6 with a 8x smaller step than the smallest h; fitted slope of error vs h, and max|dE/E0| vs h.
Output: tests/ULDM/results/time_order_*.csv, *.png (git-ignored)."""
import contextlib, io, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


t_start = time.time()

# ---------------------------------------------------------------- (a) free Gaussian packet
L, N, SIGMA, STEPS_A = 20.0, 64, 0.8, 20
with quiet():
    probe = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=1.0, h=1.0, use_gravity=False, self_int=False,
                             use_sponge=False)
hb = probe.h_bar_tilde
T_A = SIGMA ** 2 / hb                                    # beta = hb T = SIGMA^2: the packet width grows by sqrt(2)
k0 = 2.0 * np.pi / L
P = [2 * k0 * hb, -1 * k0 * hb, 0.0]                     # velocity = momentum; commensurate with the periodic box
means = [-3.0, 2.0, 0.0]
with quiet():
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=T_A, h=T_A / STEPS_A, order_of_evolution=2,
                           use_gravity=False, self_int=False, use_sponge=False)
    sim.strict_time_step = False
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="gaussian", means=means, st_deviations=[SIGMA] * 3, momenta=P,
                                          mass=1, omega=1, spin=0))
    sim.evolve(save_every=10 ** 9, diagnostics_every=10 ** 9)
psi = cp.asnumpy(sim.wave_functions[0].psi)
rho_num = np.abs(psi) ** 2
shutil.rmtree(sim.snapshot_directory, ignore_errors=True)

x = cp.asnumpy(sim.grids[0])                              # broadcast 3D grids of shape (N, N, N)
rho_exact = np.ones_like(x)
beta = hb * T_A
for d, grid in enumerate(sim.grids):
    g = cp.asnumpy(grid)
    # sum over periodic images (box large, but the drift is tens of cells)
    z = SIGMA ** 2 + 1j * beta
    amp = np.zeros_like(g, dtype=complex)
    for img in (-1, 0, 1):
        amp += np.exp(-(g - means[d] - P[d] * T_A + img * L) ** 2 / (2 * z))
    amp *= np.exp(1j * (P[d] / hb) * 0)                   # phases drop out of |psi|^2 (no cross terms: images do not overlap)
    rho_exact = rho_exact * np.abs(amp / (np.sqrt(2 * np.pi) * np.sqrt(z))) ** 2
err_a = np.sqrt(np.sum((rho_num - rho_exact) ** 2) / np.sum(rho_exact ** 2))
width_ratio = np.sqrt(1 + (beta / SIGMA ** 2) ** 2)
print(f"(a) hbar_tilde = {hb:.5f} kpc^2/Gyr, T = {T_A:.4f} Gyr, width growth {width_ratio:.3f}, shift = {np.array(P) * T_A}, "
      f"relative L2 error of |psi|^2: {err_a:.2e}")

# mid-plane cuts for the plot
mid = N // 2
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cut = (slice(None), int(np.argmin(np.abs(cp.asnumpy(sim.grids[1])[0, :, 0] - means[1] - P[1] * T_A))), int(np.argmin(np.abs(cp.asnumpy(sim.grids[2])[0, 0, :]))))
x1 = cp.asnumpy(sim.grids[0])[:, 0, 0]
ax[0].plot(x1, rho_exact[cut], label="exact")
ax[0].plot(x1, rho_num[cut], "--", label="solver")
ax[0].set(xlabel="x [kpc]", ylabel="|psi|^2", title=f"Free packet at T, rel. L2 err {err_a:.1e}")
ax[0].legend()
ax[1].semilogy(x1, np.abs(rho_num[cut] - rho_exact[cut]) + 1e-30)
ax[1].set(xlabel="x [kpc]", ylabel="| difference |", title="Absolute difference along the cut")
for a in ax:
    a.grid(True)
fig.tight_layout()
fig.savefig(OUT / "time_order_free_packet.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- (b) order of the integrator
LB, NB, EPS, MODE = 16.0, 24, 0.1, 3
HS_STEPS = [4, 8, 16, 32]                                 # steps per period
REF_STEPS = 8 * HS_STEPS[-1]
ORDERS = [2, 4, 6]


def run_jeans(order, nsteps):
    """Large-amplitude stable quantum-Jeans mode for one linear period; returns (final psi, h, energy dataframe)."""
    with quiet():
        s = Simulation_Class(dim=3, boundaries=[(-LB / 2, LB / 2)] * 3, N=NB, total_time=1.0, h=1.0, order_of_evolution=order,
                             use_gravity=True, use_sponge=False, self_int=False)
    hb_, G, k1 = s.h_bar_tilde, s.G, 2.0 * np.pi / LB
    rho0 = (hb_ * (2.2 * k1) ** 2) ** 2 / (16.0 * np.pi * G)
    k = MODE * k1
    T = 2.0 * np.pi / np.sqrt((hb_ * k ** 2 / 2.0) ** 2 - 4.0 * np.pi * G * rho0)
    s.h, s.total_time, s.num_steps, s.strict_time_step = T / nsteps, T, nsteps, False
    with quiet():
        wf = Wave_function(s, packet_type="blank", means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    wf.psi = (np.sqrt(rho0) * (1.0 + EPS * cp.cos(k * cp.asarray(s.grids[0])))).astype(cp.complex128)
    s.wave_functions.append(wf)
    with quiet():
        s.initialize_simulation()
        s.evolution.evolve(s.wave_functions, save_every=10 ** 9, diagnostics_every=1)
    snap = s.evolution.scribe.snapshot_directory
    df = pd.read_csv(Path(snap) / "energy.csv")
    shutil.rmtree(snap, ignore_errors=True)
    return cp.asnumpy(s.wave_functions[0].psi), s.h, df, rho0


psi_ref, h_ref, _, rho0 = run_jeans(6, REF_STEPS)
norm_ref = np.sqrt(np.sum(np.abs(psi_ref) ** 2))
rows = []
for order in ORDERS:
    for n in HS_STEPS:
        p, h, df, _ = run_jeans(order, n)
        err = np.sqrt(np.sum(np.abs(p - psi_ref) ** 2)) / norm_ref
        scale = abs(df["E_total"].iloc[0])
        dE = np.max(np.abs(df["E_total"] - df["E_total"].iloc[0])) / scale
        rows.append(dict(order=order, steps=n, h=h, err_psi=err, max_dE_over_E0=dE))
        print(f"(b) order {order} steps {n:3d} h = {h:.5f}  |psi - psi_ref|/|psi_ref| = {err:.3e}   max|dE/E0| = {dE:.3e}")
res = pd.DataFrame(rows)
res.to_csv(OUT / "time_order_convergence.csv", index=False)

slopes = {}
for order in ORDERS:
    r = res[res["order"] == order]
    slopes[order] = np.polyfit(np.log(r["h"]), np.log(r["err_psi"]), 1)[0]
    print(f"(b) order {order}: fitted slope of error vs h = {slopes[order]:.2f}  (smallest error {r['err_psi'].min():.2e})")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for order in ORDERS:
    r = res[res["order"] == order]
    ax[0].loglog(r["h"], r["err_psi"], "o-", label=f"order {order}, slope {slopes[order]:.2f}")
    ax[1].loglog(r["h"], r["max_dE_over_E0"], "o-", label=f"order {order}")
ax[0].set(xlabel="h [Gyr]", ylabel="||psi - psi_ref|| / ||psi_ref||", title=f"Self-convergence (ref: order 6, h/{REF_STEPS // HS_STEPS[-1]})")
ax[1].set(xlabel="h [Gyr]", ylabel="max |dE / E0|", title="Energy conservation vs step size")
for a in ax:
    a.grid(True, which="both")
    a.legend()
fig.tight_layout()
fig.savefig(OUT / "time_order_convergence.png", dpi=150)
print(f"runtime {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- asserts
assert err_a < 1e-10, f"free packet error {err_a:.2e} is above the spectral level"
assert abs(slopes[2] - 2) < 0.3, f"order 2 slope {slopes[2]:.2f}"
assert abs(slopes[4] - 4) < 0.8, f"order 4 slope {slopes[4]:.2f}"
r6 = res[res["order"] == 6]
resolved = r6[r6["err_psi"] > 1e-12]
assert len(resolved) >= 3, "INCONCLUSIVE: insufficient resolved order-6 data"
p6 = np.polyfit(np.log(resolved["h"]), np.log(resolved["err_psi"]), 1)[0]
assert p6 > 5.0, f"order 6 slope {p6:.2f}"
print("PASS")

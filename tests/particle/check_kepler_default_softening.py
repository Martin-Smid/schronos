"""Diagnostic (not a PASS/FAIL test): Kepler field error at the DEFAULT sink softening eps = 1.5 dx, and the 'checkerboard'
hypothesis for eps = dx. Reuses the functions of test_particle_kepler_field_error.py.
Configs (eps / dx, smooth_force): the test uses smooth_force=False (Nyquist modes kept); the sink default is smooth_force=True
(Nyquist modes of the source zeroed by extended_sink_spectrum).
Output: tests/particle/results/kepler_default_softening_{acc,orbit,checker}.csv and kepler_default_softening.png"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import test_particle_kepler_field_error as T
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

ACC_R = [0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
ORB_R = [0.10, 0.20, 0.25]
CONFIGS = [(1.0, False), (1.5, False), (2.0, False), (1.0, True), (1.5, True), (2.0, True)]
ORBIT_CONFIGS = [(1.5, False), (1.5, True), (1.0, True)]


def build(n_grid, eps, smooth):
    sim = Simulation_Class(dim=3, boundaries=[(-T.BOX, T.BOX)] * 3, N=n_grid, total_time=0.01, h=0.0006, order_of_evolution=2,
                           use_gravity=True, use_units=True, use_sponge=False, self_int=False)
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[T.M_SINK], initial_positions=[[0.0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=eps, smooth_force=smooth)
    sim.add_baryons(sink)
    sim.initialize_simulation()
    phi = sim.evolution._compute_sink_potential_analytic_kspace()
    return sim, sim.propagator.compute_force_grids_from_potential(phi)


def checkerboard(sim, forces, G, eps, volume, n_grid):
    """Error of the grid force at the nodes in the shell 4 dx < r < L/4: amplitude of the (-1)^(i+j+k) component and the rest."""
    dx = 2 * T.BOX / n_grid
    x = -T.BOX + dx * cp.arange(n_grid)
    X, Y, Z = cp.meshgrid(x, x, x, indexing="ij")
    r = cp.sqrt(X * X + Y * Y + Z * Z)
    r_safe = cp.where(r > 0, r, 1.0)
    a = cp.asarray(T.analytic_acceleration(G, eps, volume, cp.asnumpy(r_safe)))
    sign = (-1.0) ** (cp.arange(n_grid)[:, None, None] + cp.arange(n_grid)[None, :, None] + cp.arange(n_grid)[None, None, :])
    shell = (r > 4 * dx) & (r < 0.25 * 2 * T.BOX)
    err_vec_sq, chk_vec_sq = 0.0, 0.0
    for F, C in zip(forces, (X, Y, Z)):
        e = (F + a * C / r_safe)[shell]                   # grid force minus analytic (analytic = -a r_hat)
        s = sign[shell]
        c = float((e * s).mean())                         # checkerboard amplitude
        err_vec_sq += float((e ** 2).mean())
        chk_vec_sq += c * c
    a_rms = float(cp.sqrt((a[shell] ** 2).mean()))
    return np.sqrt(err_vec_sq) / a_rms, np.sqrt(chk_vec_sq) / a_rms


acc_rows, orb_rows, chk_rows = [], [], []
for n in T.GRIDS:
    dx = 2 * T.BOX / n
    for eps_dx, smooth in CONFIGS:
        eps = eps_dx * dx
        sim, forces = build(n, eps, smooth)
        G, volume = float(sim.G), (2 * T.BOX) ** 3
        probe = T.build_particle(sim, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        for r_l in ACC_R:
            vec, rad, tan = T.acceleration_error(probe, forces, G, eps, volume, r_l * 2 * T.BOX)
            acc_rows.append(dict(N=n, eps_over_dx=eps_dx, smooth_force=smooth, r_over_L=r_l, err_vector=vec, err_radial=rad, err_tangential=tan))
        tot, chk = checkerboard(sim, forces, G, eps, volume, n)
        nyq = np.exp(-0.5 * (np.pi * eps_dx) ** 2)
        chk_rows.append(dict(N=n, eps_over_dx=eps_dx, smooth_force=smooth, shell_rms_error=tot, checkerboard_part=chk, nyquist_gauss=nyq))
        print(f"N={n} eps={eps_dx} dx smooth={smooth}: shell force error rms {tot:.2e}, checkerboard part {chk:.2e}, exp(-pi^2 e^2/2) {nyq:.1e}")
        if (eps_dx, smooth) in ORBIT_CONFIGS:
            for r_l in ORB_R:
                r0 = r_l * 2 * T.BOX
                v0 = np.sqrt(r0 * T.analytic_acceleration(G, eps, volume, r0))
                omega = v0 / r0
                h = 2 * np.pi / omega / T.STEPS_PER_ORBIT
                ns = T.N_ORBITS * T.STEPS_PER_ORBIT
                d, w, L = T.orbit_errors(*T.run_orbit(sim, forces, r0, v0, h, ns), r0, omega, ns * h)
                orb_rows.append(dict(N=n, eps_over_dx=eps_dx, smooth_force=smooth, r_over_L=r_l, radius_drift=d, omega_error=w, ang_mom_change=L))
                print(f"   orbit r/L={r_l}: drift {d:.2e} omega {w:.2e} L {L:.2e}")
        del sim, forces, probe
        cp.get_default_memory_pool().free_all_blocks()

acc, orb, chk = pd.DataFrame(acc_rows), pd.DataFrame(orb_rows), pd.DataFrame(chk_rows)
acc.to_csv(T.OUT / "kepler_default_softening_acc.csv", index=False)
orb.to_csv(T.OUT / "kepler_default_softening_orbit.csv", index=False)
chk.to_csv(T.OUT / "kepler_default_softening_checker.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for smooth, ls, a in ((False, "-", ax[0]), (True, "-", ax[1])):
    for eps_dx, col in ((1.0, "tab:red"), (1.5, "tab:green"), (2.0, "tab:blue")):
        for n, mk in zip(T.GRIDS, "ovs"):
            s = acc[(acc.eps_over_dx == eps_dx) & (acc.smooth_force == smooth) & (acc.N == n)]
            a.plot(s.r_over_L, s.err_vector, ls, color=col, marker=mk, ms=4, alpha=0.4 + 0.2 * T.GRIDS.index(n), label=f"eps={eps_dx} dx, N={n}")
    a.set(yscale="log", xlabel="r / L", ylabel="acceleration error", title=f"smooth_force={smooth}" + (" (test setting)" if not smooth else " (sink default)"))
    a.grid(True, which="both", alpha=0.3)
ax[0].legend(fontsize=6, ncol=3)
for eps_dx, col in ((1.0, "tab:red"), (1.5, "tab:green"), (2.0, "tab:blue")):
    for smooth, ls in ((False, "-"), (True, "--")):
        s = chk[(chk.eps_over_dx == eps_dx) & (chk.smooth_force == smooth)]
        ax[2].plot(s.N, s.shell_rms_error, ls, color=col, marker="o", label=f"eps={eps_dx} dx, smooth={smooth}")
        ax[2].plot(s.N, s.checkerboard_part, ls, color=col, marker="x", alpha=0.5)
ax[2].set(xscale="log", yscale="log", xlabel="N", ylabel="rms force error in shell 4dx<r<L/4 (o), checkerboard part (x)")
ax[2].legend(fontsize=6)
ax[2].grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(T.OUT / "kepler_default_softening.png", dpi=140)
print("done")

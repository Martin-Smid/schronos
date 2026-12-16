"""Optics test 6: planar step-index waveguide (slab, V = -V0 for |x| < a): guided-mode propagation constants and profiles.

Mapping: see optics_common.py (k = 1, hbar = m = 1). A well V = -V0 is a core of higher index: dn/n0 = V0 / k. One transverse dimension (planar guide).
Exact modes (Saleh & Teich sec. 7.2, Marcuse; written in waveguide_modes.py, roots by brentq of the transcendental equations, independent of the
solver): kappa = sqrt(-2E), q = sqrt(2 (E + V0)); even modes q tan(q a) = kappa, odd modes -q cot(q a) = kappa; a mode is A = psi_m(x) exp(-i E_m z),
the propagation constant is beta = k - E_m (the test compares the "energies" E_m). V0 = 2, a = 2: V = sqrt(2 V0) a = 4 -> 3 guided modes (even, odd, even),
E = -1.80395, -1.23456, -0.38422 (printed). The exact profiles are launched (a) one at a time for mode 0 (stationarity of |A|^2) and (b) as the superposition
0.7 psi_0 + 0.5 psi_1 + 0.35 psi_2 (normalised), for which the exact field is sum_m c_m psi_m exp(-i E_m z).
Compared: (i) relative L2 error of the full field over z = 0 ... 5; (ii) the rate of the unwrapped phase of the overlaps <psi_m | A(z)> against -E_m
(from a linear fit over z); (iii) the modulus of the overlaps (constant c_m); (iv) max |I(z) - I(0)| / max I for the single mode (stationary
intensity); (v) mode count. Grid: N = 1536, dx = a / 75.5 (the core edges lie halfway between grid points), L = 40.7, order 2, h = 0.005.
IMPORTANT, a measured property of the solver (not of the test): with a DISCONTINUOUS index the split-step scheme with the spectral
kinetic term shows ORDER REDUCTION: the L2 error of the field at fixed z decreases only ~ h (not h^2; order 4 is worse than order 2 at the same cost:
error 3e-2 at h = 0.1, order 4), and does not improve with a finer grid at fixed h (a finer grid adds more of the high-k kink content). The
eigenvalues of the discrete space operator are accurate (dx^2: 1.6e-5 at dx = 0.026; checked against a dense diagonalisation in the report), so the
propagation constants converge much faster than the field. The thresholds therefore are those of this configuration, not of the smooth case.
Measured (RTX 3070, z = 0 ... 5): single mode: max|I - I0| / I_max 4.1e-3, L2 5.7e-3, E_0 error 1.1e-5; three modes: L2 1.3e-2, |E_num - E| = 1.0e-5, 3.5e-6, 1.6e-5,
drift of |c_m| 1.6e-5, 1.4e-4, 1.3e-5. The big L2 compared with the tiny E and |c_m| errors means that the error vector is orthogonal to the guided
modes: ~4e-4 of the power is scattered into non-guided (radiation) components by the splitting error at the index discontinuity.
Limits (3x, rounded): intensity 1.3e-2, L2 single 1.8e-2 / three modes 4e-2, E 5e-5 (single 4e-5), |c_m| 5e-4.
Figure: tests/ULDM/results/optics/optics_waveguide.png (mode profiles analytic vs solver after z = 5 and the propagation constants)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import waveguide_modes as wm

V0, A = 2.0, 2.0
N = 1536
DX = A / 75.5
L = N * DX
H, SPP, NSNAP = 0.005, 200, 5


def main():
    t0 = time.time()
    modes = wm.single_modes(V0, A)
    assert len(modes) == int(np.ceil(2 * A * np.sqrt(2 * V0) / np.pi)) == 3, "number of guided modes"
    x = oc.grid_axes(N, L, 1)[0]
    prof = [wm.single_profile(x, E, p, V0, A) for E, p in modes]
    assert all(abs(np.sum(f ** 2) * DX - 1) < 1e-6 for f in prof)
    assert abs(np.sum(prof[0] * prof[1]) * DX) < 1e-12 and abs(np.sum(prof[0] * prof[2]) * DX) < 1e-6, "modes orthogonal"
    Vf = lambda g: np.where(np.abs(g[0]) < A, -V0, 0.0)
    # (a) single mode: stationary intensity
    f0 = prof[0].astype(complex)
    z, psi = oc.run_solver(1, N, L, lambda ax: f0, h=H, steps_per_snap=SPP, n_snap=NSNAP, V_func=Vf, order=2)
    I = np.abs(psi) ** 2
    e_stat = np.abs(I - I[0]).max() / I[0].max()
    ovl = np.array([np.sum(prof[0] * p) * DX for p in psi])
    rate0 = np.polyfit(z, np.unwrap(np.angle(ovl)), 1)[0]
    e_l2_single = max(oc.l2_rel(p, f0 * np.exp(-1j * modes[0][0] * zz), 1.0) for p, zz in zip(psi, z))
    print(f"(a) mode 0: max|I-I0|/Imax {e_stat:.1e}, L2 {e_l2_single:.1e}, E = {-rate0:.6f} (exact {modes[0][0]:.6f}, diff {abs(-rate0 - modes[0][0]):.1e}) (wall {oc.run_solver.last_wall:.1f} s)")
    # (b) three modes
    c = np.array([0.7, 0.5, 0.35])
    c = c / np.linalg.norm(c)
    psi0 = sum(ci * f for ci, f in zip(c, prof)).astype(complex)
    z, psi = oc.run_solver(1, N, L, lambda ax: psi0, h=H, steps_per_snap=SPP, n_snap=NSNAP, V_func=Vf, order=2)
    ex = np.array([sum(ci * f * np.exp(-1j * E * zz) for ci, f, (E, p) in zip(c, prof, modes)) for zz in z])
    e_l2 = max(oc.l2_rel(p, e, 1.0) for p, e in zip(psi, ex))
    ov = np.array([[np.sum(f * p) * DX for f in prof] for p in psi])
    dE, dmod = [], []
    for m, (E, par) in enumerate(modes):
        rate = np.polyfit(z, np.unwrap(np.angle(ov[:, m])), 1)[0]
        dE.append(abs(-rate - E))
        dmod.append(np.abs(np.abs(ov[:, m]) - c[m]).max())
    print(f"(b) 3 modes: L2 {e_l2:.1e}; |E_num - E| = " + ", ".join(f"{d:.1e}" for d in dE) + "; |c_m| drift " + ", ".join(f"{d:.1e}" for d in dmod)
          + f" (wall {oc.run_solver.last_wall:.1f} s)")
    assert e_stat < 1.3e-2, "stationary intensity"
    assert e_l2_single < 1.8e-2 and e_l2 < 4e-2, "field L2 (limited by the order reduction at the discontinuity, see docstring)"
    assert max(dE) < 5e-5 and abs(-rate0 - modes[0][0]) < 4e-5, "propagation constants"
    assert max(dmod) < 5e-4, "mode powers"
    plot(x, modes, prof, psi[-1], c, z[-1], z, ov)
    print(f"PASS: step-index slab waveguide, 3 guided modes ({time.time() - t0:.1f} s)")


def plot(x, modes, prof, psi_end, c, zend, z, ov):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    m = np.abs(x) < 8
    cols = ["#1f3b73", "#4c8c4a", "#b5651d"]
    for k, (f, (E, par)) in enumerate(zip(prof, modes)):
        ax[0].plot(x[m], f[m], color=cols[k], label=f"mode {k} ({par}), E = {E:.4f}")
    exact_end = sum(ci * f * np.exp(-1j * E * zend) for ci, f, (E, p) in zip(c, prof, modes))
    ax[0].plot(x[m], np.abs(exact_end)[m], color="k", lw=1.0, label="|A(z=5)| analytic, 3 modes")
    ax[0].plot(x[m][::8], np.abs(psi_end)[m][::8], "o", ms=3, mfc="none", color="#d1495b", label="|A(z=5)| solver")
    ax[0].axvspan(-A, A, color="0.93", zorder=0)
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("mode profile / |A|")
    ax[0].legend(fontsize=7)
    for k, (E, par) in enumerate(modes):
        ph = np.unwrap(np.angle(ov[:, k]))
        ax[1].plot(z, -E * z, color=cols[k], label=f"-E_{k} z (analytic)")
        ax[1].plot(z, ph, "o", ms=4, mfc="none", color="#d1495b", label="solver overlap phase" if k == 0 else None)
    ax[1].set_xlabel("z")
    ax[1].set_ylabel("phase of <psi_m | A(z)>")
    ax[1].legend(fontsize=7)
    fig.suptitle("Step-index slab waveguide (V0 = 2, a = 2): guided modes")
    oc.save_fig(fig, "optics_waveguide.png")


if __name__ == "__main__":
    main()

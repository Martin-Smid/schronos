"""Optics test 7: directional coupler = two identical parallel slab waveguides: power transfer between the guides, cos^2(pi z / (2 Lc)).

Mapping: see optics_common.py (k = 1). Two cores V = -V0, |x -+ c| < a (a = 1, V0 = 1, c = 1.6: gap 0.6; each guide alone has ONE guided mode,
E_1 = -0.6039), one transverse dimension. Light is launched into the isolated mode of the left guide (written from the single-well
transcendental equation, waveguide_modes.py) and the power in each half-plane is followed along z.
Reference (Yariv, Coupled-mode theory for guided-wave optics 1973; Saleh & Teich sec. 7.4 / Okamoto, Fundamentals of Optical Waveguides ch. 4): the
double well has an even and an odd supermode with E_e < E_o (exact roots of the matching equations by brentq, waveguide_modes.double_modes,
independent of the solver and of any finite-difference solve; E_e = -0.66138, E_o = -0.53846). The launched field expanded in them,
c_e = <psi_e|psi_iso>, c_o = <psi_o|psi_iso> (|c_e|^2 + |c_o|^2 = 1 - radiation overlap), evolves exactly (guided subspace) as
c_e psi_e exp(-i E_e z) + c_o psi_o exp(-i E_o z); the power in the right half-plane is P_R(z) = int_{x>0} |A|^2 dx.
Coupling length L_c = pi / (E_o - E_e) = 25.56 (full transfer of the coupled-mode theory: P_R = sin^2(pi z / (2 L_c))). Compared:
(i) P_R(z) numerics vs the exact supermode expression at z = 0 ... 25.6 (16 snapshots), maximum difference;
(ii) P_R(z) numerics vs the textbook coupled-mode formula sin^2(pi z / (2 L_c)), maximum difference (the formula is approximate: it neglects the
non-orthogonality of the isolated modes; the difference is the size of that approximation);
(iii) total power in the box (unitarity), and the power in the radiation components 1 - |c_e|^2 - |c_o|^2 of the launched state.
Solver: order 2, h = 0.01, N = 900, L = 24 (dx = 0.02667: the four core edges lie halfway between grid points); with a discontinuous index the
splitting error is first order in h (see the waveguide test), the P(z) curve is much less sensitive than the field.
Measured (RTX 3070): |c_e|^2 = 0.5966, |c_o|^2 = 0.4022 (not 1/2 each: the isolated modes are not orthogonal), radiation overlap 1.2e-3;
max |P_R solver - exact supermodes| 5.1e-3; max |P_R solver - sin^2| 3.1e-2, of which the textbook formula itself deviates from the exact
supermode result by 3.2e-2 (max transfer 0.970 instead of 1); max |P_L + P_R - 1| 4.4e-9. Limits (3x): 1.6e-2 for the solver vs exact,
1.5e-8 for the power; and the solver must be at least 2x closer to the exact supermode result than the textbook formula is.
Figure: tests/ULDM/results/optics/optics_coupler.png (P_left, P_right vs z, analytic solid, solver markers) and the supermode profiles."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import waveguide_modes as wm

V0, A, C = 1.0, 1.0, 1.6
N, L = 900, 24.0
DX = L / N
H, SPP, NSNAP = 0.01, 160, 16


def main():
    t0 = time.time()
    assert abs(0.6 / DX % 1 - 0.5) < 1e-9 and abs(2.6 / DX % 1 - 0.5) < 1e-9, "core edges halfway between grid points"
    x = oc.grid_axes(N, L, 1)[0]
    (E1, par1), = wm.single_modes(V0, A)
    dm = wm.double_modes(V0, A, C)
    Ee, Eo = dm["even"][0], dm["odd"][0]
    Lc = np.pi / (Eo - Ee)
    psi_e = wm.double_profile(x, Ee, "even", V0, A, C)
    psi_o = wm.double_profile(x, Eo, "odd", V0, A, C)
    iso = wm.single_profile(x + C, E1, par1, V0, A)                   # isolated mode of the left guide, centre x = -C
    ce, co = np.sum(psi_e * iso) * DX, np.sum(psi_o * iso) * DX
    rad = 1 - ce ** 2 - co ** 2
    right = x > 0
    print(f"E_e = {Ee:.6f}, E_o = {Eo:.6f}, L_c = {Lc:.3f}; launched: |c_e|^2 = {ce**2:.5f}, |c_o|^2 = {co**2:.5f}, radiation overlap {rad:.1e}")
    Vf = lambda g: np.where((np.abs(g[0]) > C - A) & (np.abs(g[0]) < C + A), -V0, 0.0)
    z, psi = oc.run_solver(1, N, L, lambda ax: iso.astype(complex), h=H, steps_per_snap=SPP, n_snap=NSNAP, V_func=Vf, order=2)
    ex = np.array([ce * psi_e * np.exp(-1j * Ee * zz) + co * psi_o * np.exp(-1j * Eo * zz) for zz in z])
    PR = np.array([np.sum(np.abs(p[right]) ** 2) * DX for p in psi])
    PL = np.array([np.sum(np.abs(p[~right]) ** 2) * DX for p in psi])
    PRex = np.array([np.sum(np.abs(e[right]) ** 2) * DX for e in ex])
    PRcm = np.sin(np.pi * z / (2 * Lc)) ** 2
    e_ex = np.abs(PR - PRex).max()
    e_cm = np.abs(PR - PRcm).max()
    e_cm_ex = np.abs(PRex - PRcm).max()
    e_tot = np.abs(PR + PL - 1).max()
    print(f"P_R(z): max|solver - exact supermodes| {e_ex:.1e}; max|solver - sin^2(pi z/2Lc)| {e_cm:.1e} (exact vs textbook {e_cm_ex:.1e}); "
          f"max|P_L + P_R - 1| {e_tot:.1e}; P_R at z = {z[-1]:.1f}: {PR[-1]:.4f} (wall {oc.run_solver.last_wall:.1f} s)")
    assert abs(z[-1] - Lc) < 0.1 * Lc, "the run should span one coupling length"
    assert PR[-1] > 0.95, "nearly full transfer at z = L_c"
    assert e_ex < 1.6e-2 and e_tot < 1.5e-8, "power transfer"
    assert e_ex < 0.5 * e_cm_ex, "the solver must follow the exact supermode result, not only the approximate textbook formula"
    plot(x, z, PR, PL, PRex, PRcm, Lc, psi_e, psi_o, Vf)
    print(f"PASS: directional coupler, supermode splitting and power transfer ({time.time() - t0:.1f} s)")


def plot(x, z, PR, PL, PRex, PRcm, Lc, psi_e, psi_o, Vf):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
    zz = np.linspace(0, z[-1], 300)
    ax[0].plot(z, 1 - PRex, color="#1f3b73", label="analytic left guide (supermodes)")
    ax[0].plot(z, PRex, color="#4c8c4a", label="analytic right guide (supermodes)")
    ax[0].plot(zz, np.cos(np.pi * zz / (2 * Lc)) ** 2, color="0.6", lw=1.0, label="coupled-mode theory cos^2(pi z / 2 L_c)")
    ax[0].plot(z, PL, "o", ms=4, mfc="none", color="#d1495b", label="solver left")
    ax[0].plot(z, PR, "s", ms=4, mfc="none", color="#d1495b", label="solver right")
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("power in the guide")
    ax[0].legend(fontsize=7)
    m = np.abs(x) < 6
    ax[1].plot(x[m], psi_e[m], label="even supermode", **oc.ANALYTIC)
    ax[1].plot(x[m], psi_o[m], label="odd supermode", color="#4c8c4a")
    ax[1].plot(x[m], -0.15 * Vf([x])[m], color="0.7", lw=1.0, label="-V (cores)")
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("supermode profile")
    ax[1].legend(fontsize=7)
    fig.suptitle("Directional coupler of two identical slab guides")
    oc.save_fig(fig, "optics_coupler.png")


if __name__ == "__main__":
    main()

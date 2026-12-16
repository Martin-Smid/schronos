"""Optics test 12 (Kerr): the 2D Townes soliton and the critical power of self-focusing (two transverse dimensions, cubic nonlinearity).

Mapping: see optics_common.py / kerr_common.py (i dA/dz = -(1/2) Laplacian A + g |A|^2 A, g < 0, two transverse dimensions, k = 1).
Conversion to the standard normalisation i phi_t + Laplacian phi + |phi|^2 phi = 0 (Fibich, The Nonlinear Schroedinger Equation, 2015, ch. 2 and 5; Chiao, Garmire & Townes 1964):
multiply the equation by 2 and put t = z / 2: i A_t + Laplacian A + 2 |g| |A|^2 A = 0, hence phi = sqrt(2 |g|) A, and
    N_std = int |phi|^2 d^2x = 2 |g| P,   P = int |A|^2 d^2x   (the beam power),   critical power  P_c = N_c / (2 |g|),  N_c = 11.70.
The Townes profile R(r): R'' + R'/r - R + R^3 = 0, R'(0) = 0, R(inf) = 0; the stationary solution is phi = R(r) exp(i t), i.e. A = R(r) / sqrt(2 |g|) exp(i z / 2).
R and N_c = 2 pi int R^2 r dr are computed here by shooting on R(0) (bisection, scipy solve_ivp) in kerr_common.townes(): R(0) = 2.20620, N_c = 11.7009 (literature 2.2062, 11.70);
the check is |N_c - 11.70| < 5e-3 and that the scale-free statement holds in the solver's convention: the sampled profile has 2 |g| P = N_c.
Beam-power dependence is the physics: P = alpha^2 P_c with the Townes shape scaled in amplitude (g = -1):
  alpha^2 = 1.0   : stationary (the exact solution; unstable, but the instability grows slowly from rounding noise): |A| keeps its shape, L2 error against A exp(i z / 2),
  alpha^2 = 0.8   : below the critical power: diffracts, the peak intensity falls monotonically (to < 0.3 of the initial at z = 4),
  alpha^2 = 1.2   : above: collapses; the peak intensity grows > 10x within z = 2.5 (the grid dx = 0.23 stops the growth later: only the onset is tested).
Only this qualitative threshold is tested (the exact collapse threshold of a perturbed Townes profile is resolution dependent: sub-% shifts of the norm decide the fate).
Box L = 30, N = 128. Backends: independent reference Strang NLSE (order 2, h = 0.025) and the solver with the Kerr term (order 4, h = 0.025), else PENDING.
Measured (RTX 3070): N_c = 11.7009, R(0) = 2.20620 (limits 5e-3 / 1e-4 from the literature values); stationary Townes: solver L2 3.6e-4, peak ratio within 2e-4, reference (order 2, h = 0.025)
7.4e-3; alpha^2 = 0.8: peak(z = 4) / peak(0) = 0.23 (monotonic); alpha^2 = 1.2: peak growth 27x (solver) / 27x (reference) by z = 2.5. Limits: L2 1.2e-3 (solver) / 2.2e-2 (reference). Figure: tests/ULDM/results/optics/optics_kerr_townes.png (R(r), peak intensity vs z for the three powers)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import kerr_common as kc

N, L, G = 128, 30.0, -1.0
NSNAP, ZSTEP = 8, 0.5
LIMITS = {"reference": 2.2e-2, "solver": 1.2e-3}     # stationary Townes: relative L2 of A vs the exact A exp(i z / 2), measured values below


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 2)[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    r, R, Nc, R0 = kc.townes()
    assert abs(Nc - 11.70) < 5e-3 and abs(R0 - 2.2062) < 1e-4, (Nc, R0)
    prof = np.interp(np.hypot(X, Y), r, R, right=0.0) / np.sqrt(2 * abs(G))
    Pc = np.sum(prof ** 2) * (L / N) ** 2
    assert abs(2 * abs(G) * Pc / Nc - 1) < 1e-4, "2|g| P of the sampled profile must be N_c"
    print(f"Townes: R(0) = {R0:.5f}, N_c = {Nc:.4f}; sampled 2|g| P = {2 * abs(G) * Pc:.4f}")
    bl = kc.backends()
    out = {}
    for name, prop in bl:
        h = 0.025 if name == "reference" else 0.025
        spp = int(round(ZSTEP / h))
        for a2 in (1.0, 0.8, 1.2):
            z, psi = prop(np.sqrt(a2) * prof + 0j, 2, N, L, G, h, spp, NSNAP)
            pk = np.abs(psi).max(axis=(1, 2)) ** 2 / np.abs(psi[0]).max() ** 2
            out[(name, a2)] = (z, pk)
            if a2 == 1.0:
                err = max(oc.l2_rel(p, prof * np.exp(0.5j * zz), 1.0) for p, zz in zip(psi, z))
                print(f"{name:9s} alpha^2 = 1.0: stationary Townes, L2 {err:.1e}, peak ratio range {pk.min():.5f} .. {pk.max():.5f}")
                assert err < LIMITS[name], (name, err)
            elif a2 < 1:
                print(f"{name:9s} alpha^2 = 0.8: peak(z = 4) / peak(0) = {pk[-1]:.3f}, monotonic: {bool(np.all(np.diff(pk) < 0))}")
                assert np.all(np.diff(pk) < 0) and pk[-1] < 0.3, (name, pk)
            else:
                k25 = int(round(2.5 / ZSTEP))
                print(f"{name:9s} alpha^2 = 1.2: peak ratio max over z <= 2.5: {pk[:k25 + 1].max():.1f}")
                assert pk[:k25 + 1].max() > 10, (name, pk)
    plot(r, R, out, bl)
    kc.finish("2D Townes profile and critical power", bl, t0)


def plot(r, R, out, bl):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(r, R, label="Townes R(r) (shooting)", **oc.ANALYTIC)
    ax[0].set_xlim(0, 7)
    ax[0].set_xlabel("r")
    ax[0].set_ylabel("R")
    ax[0].legend(fontsize=8)
    name = bl[-1][0]
    for a2, c in ((0.8, "#4c8c4a"), (1.0, "#1f3b73"), (1.2, "#d1495b")):
        z, pk = out[(name, a2)]
        ax[1].semilogy(z, pk, "o--", ms=3, color=c, label=f"P = {a2} P_c ({name})")
    ax[1].axhline(1.0, color="0.7", lw=1.0)
    ax[1].set_xlabel("z")
    ax[1].set_ylabel("peak |A|^2 / initial")
    ax[1].legend(fontsize=8)
    fig.suptitle("Kerr, two transverse dimensions: critical power")
    oc.save_fig(fig, "optics_kerr_townes.png")


if __name__ == "__main__":
    main()

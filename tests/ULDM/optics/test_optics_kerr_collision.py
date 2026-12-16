"""Optics test 11 (Kerr): collisions of spatial solitons in a 1D Kerr slab: conserved quantities, phase-dependent force, N = 2 higher-order soliton.

Mapping: see optics_common.py / kerr_common.py (i dA/dz = -(1/2) A'' + g |A|^2 A, g = -1 here, so a = 1 gives A = sech(x) exp(i z / 2), kappa = 1).
There is no closed-form two-soliton field to compare with point by point (it exists, but is not independent of the integrability theory); the tests use
(a) conserved quantities of the NLSE (Zakharov & Shabat 1972): mass N = int |A|^2, momentum P = Im int A* A_x, Hamiltonian E = int (|A_x|^2 / 2 + (g/2)|A|^4);
    two equal solitons sech(x -+ 8) exp(+-i x) (relative velocity 2) collide at z = 8 and separate again: integrable, ELASTIC: the amplitudes after the collision
    are 1 (peak |A| = 1) and N, P, E are conserved. Compared: relative drift of N, P (absolute, P = 0), E, and the peak amplitude after the collision (z = 16);
(b) the phase-dependent interaction of two close solitons sech(x - x0) + exp(i phi) sech(x + x0), x0 = 1.2 (Gordon 1983: in-phase attract, out-of-phase repel,
    Kodama & Hasegawa 1987 / Agrawal ch. 5.4): the rms width W^2(z) = <x^2>: in phase (phi = 0) it must oscillate and fall below 0.6 of its initial value
    (attraction, periodic collisions); out of phase (phi = pi) it must grow monotonically (repulsion) to more than 10x its initial value at z = 12;
(c) higher-order soliton N = 2, A(x, 0) = 2 sech(x), g = -1 (Satsuma & Yajima 1974; Agrawal ch. 5.3): the intensity profile |A|^2 is periodic in z with the soliton
    period z_0 = pi / 2: |A(x, z_0)|^2 = |A(x, 0)|^2 (compared as relative L2 of |A|^2), but at z_0 / 2 it is different (the breathing is visible: max deviation > 0.5).
Backends (kerr_common.backends): independent reference Strang NLSE (order 2) and the solver with self_int_model = 'kerr' (order 4) when available (else PENDING).
The reference proves the test logic; its limits are looser (second order in h).
Measured (RTX 3070): reference (h = 0.02): dN 8e-14, dP 2e-13, dE 5.7e-4, peak after 0.9985, N = 2 recurrence 8e-4; solver (order 4, h = 0.04): dN 7e-14,
dP 9e-13, dE 2.8e-7, peak 0.9984, N = 2 recurrence 1.2e-3; <x^2> in phase 1.97 -> min 0.81, out of phase 3.0 -> 66.4 (both backends). Limits (3x): see LIMITS. Figure: tests/ULDM/results/optics/optics_kerr_collision.png."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import kerr_common as kc

N, L = 256, 40.0
G = -1.0
# (dN, dP, dE relative to |E0|, |peak - 1| after the collision, N=2 recurrence error, max in-phase W^2 ratio)
LIMITS = {"reference": dict(dN=1e-12, dP=1e-12, dE=1.8e-3, peak=5e-3, rec=2.5e-3),
          "solver": dict(dN=1e-12, dP=1e-12, dE=9e-7, peak=5e-3, rec=4e-3)}


def w2(psi, x):
    I = np.abs(psi) ** 2
    return float(np.sum(I * x ** 2) / np.sum(I))


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 1)[0]
    bl = kc.backends()
    res = {}
    for name, prop in bl:
        lim = LIMITS[name]
        h = 0.02 if name == "reference" else 0.04
        # (a) elastic collision
        psi0 = 1 / np.cosh(x - 8) * np.exp(-1j * x) + 1 / np.cosh(x + 8) * np.exp(1j * x)
        spp = int(round(2.0 / h))
        z, psi = prop(psi0, 1, N, L, G, h, spp, 8)
        dx = L / N
        N_ = np.array([kc.mass(p, dx) for p in psi])
        P_ = np.array([kc.momentum(p, N, L) for p in psi])
        E_ = np.array([kc.energy(p, N, L, G) for p in psi])
        dN, dP, dE = np.abs(N_ / N_[0] - 1).max(), np.abs(P_ - P_[0]).max(), np.abs(E_ / E_[0] - 1).max()
        peak = max(np.abs(psi[-1][x > 0]).max(), np.abs(psi[-1][x < 0]).max())
        print(f"{name:9s} (a) collision: dN {dN:.1e}, dP {dP:.1e} (P = 0 by symmetry, N = {N_[0]:.2f}), dE {dE:.1e}, peak after {peak:.4f}")
        assert dN < lim["dN"] and dP < lim["dP"] and dE < lim["dE"] and abs(peak - 1) < lim["peak"], (name, dN, dP, dE, peak)
        # (b) phase dependent force
        W = {}
        for phi in (0.0, np.pi):
            p0 = 1 / np.cosh(x - 1.2) + np.exp(1j * phi) / np.cosh(x + 1.2)
            z2, psi2 = prop(p0, 1, N, L, G, h, int(round(1.0 / h)), 12)
            W[phi] = np.array([w2(p, x) for p in psi2])
        print(f"{name:9s} (b) <x^2>: in phase min {W[0.0].min():.2f} (start {W[0.0][0]:.2f}), out of phase {W[np.pi][0]:.2f} -> {W[np.pi][-1]:.1f}")
        assert W[0.0].min() < 0.6 * W[0.0][0] and W[0.0][-1] > W[0.0].min() + 0.5, "in phase: attraction and oscillation"
        assert np.all(np.diff(W[np.pi]) > 0) and W[np.pi][-1] > 10 * W[np.pi][0], "out of phase: repulsion"
        # (c) N = 2 higher-order soliton
        n = 100
        z3, psi3 = prop(2 / np.cosh(x) + 0j, 1, N, L, G, (np.pi / 2) / (4 * n) if name == "reference" else (np.pi / 2) / (4 * 25), n if name == "reference" else 25, 4)
        I = np.abs(psi3) ** 2
        rec = oc.l2_rel(I[4], I[0], 1.0)
        dev_half = np.abs(I[2] - I[0]).max()
        print(f"{name:9s} (c) N = 2: z = {z3[-1]:.4f} (pi/2 = {np.pi / 2:.4f}), |A|^2 recurrence error {rec:.1e}, deviation at z0/2: {dev_half:.2f}")
        assert rec < lim["rec"] and dev_half > 0.5, (name, rec, dev_half)
        res[name] = (x, W, psi, z, I)
    plot(res, bl)
    kc.finish("Kerr soliton collisions", bl, t0)


def plot(res, bl):
    plt = oc.style()
    name = bl[-1][0]
    x, W, psi, z, I = res[name]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    zz = np.arange(len(W[0.0]))
    ax[0].plot(zz, W[0.0], "o--", ms=4, color="#1f3b73", label="in phase (attract)")
    ax[0].plot(zz, W[np.pi], "s--", ms=4, color="#d1495b", label="out of phase (repel)")
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("<x^2>")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    ax[1].imshow(np.abs(psi).T ** 2, origin="lower", aspect="auto", extent=[0, z[-1], x[0], x[-1]], cmap="viridis")
    ax[1].set_xlabel("z")
    ax[1].set_ylabel("x")
    ax[1].set_title("elastic collision |A|^2")
    ax[2].plot(x, I[0], label="z = 0", **oc.ANALYTIC)
    ax[2].plot(x, I[2], color="0.6", label="z = pi/4")
    ax[2].plot(x[::4], I[4][::4], "o", ms=3, mfc="none", color="#d1495b", label="z = pi/2")
    ax[2].set_xlim(-6, 6)
    ax[2].set_xlabel("x")
    ax[2].set_ylabel("|A|^2, N = 2")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"Kerr slab, soliton collisions ({name})")
    oc.save_fig(fig, "optics_kerr_collision.png")


if __name__ == "__main__":
    main()

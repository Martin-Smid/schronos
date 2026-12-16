"""Optics test 9 (Kerr): fundamental bright spatial soliton in a 1D Kerr slab: sech profile propagates unchanged.

Mapping: see optics_common.py / kerr_common.py: i dA/dz = -(1/2) A'' + g |A|^2 A, g = -k n2 / n0 < 0 (self-focusing), k = 1.
Exact solution (derived here; Zakharov & Shabat 1972; Agrawal, Nonlinear Fiber Optics ch. 5; Saleh & Teich sec. 19.8): insert A = a sech(kappa x) exp(-i E z)
into the equation, use (sech)'' = kappa^2 (sech - 2 sech^3): the sech and sech^3 terms give
    kappa = a sqrt(|g|),     E = -kappa^2 / 2 = -|g| a^2 / 2,     A(x, z) = a sech(a sqrt(|g|) x) exp(+i |g| a^2 z / 2).
Two cases: (a = 1, g = -1) and (a = 1.5, g = -0.5, kappa = 1.0607). Compared: relative L2 error of the complex field at z = 0 ... 6 (8 snapshots), the peak |A|
(constant), the mass drift. Box L = 40, N = 256.
Backends (kerr_common.backends): the independent reference Strang split-step NLSE written in kerr_common.py (order 2, h = 0.01, proves the test logic) and
the solver with self_int_model = 'kerr' (order 4, h = 0.05) when Simulation_Class has it, otherwise the test prints PENDING and runs the reference only.
Measured (RTX 3070): reference (order 2, h = 0.01) L2 5.9e-5 / 8.4e-5 (second order: 1.5e-5 / 2.1e-5 at h = 0.005), |dN/N| 6e-14;
solver (order 4, h = 0.05) L2 1.5e-7 / 2.5e-7, |dN/N| 3e-14, peak deviation 3.3e-7. Limits (code): reference 2.5e-4 / 1e-12 / 8e-5, solver 8e-7 / 1e-12 / 1e-6.
The linear control (g = 0) must spread (L2 > 0.5). Figure: tests/ULDM/results/optics/optics_kerr_soliton.png."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import kerr_common as kc

N, L = 256, 40.0
CASES = ((1.0, -1.0), (1.5, -0.5))
NSNAP, ZEND = 8, 6.0
LIMITS = {"reference": (2.5e-4, 1e-12, 8e-5), "solver": (8e-7, 1e-12, 1e-6)}       # (relative L2, |dN/N|, peak deviation): 3x the measured values


def exact(x, z, a, g):
    kappa = a * np.sqrt(-g)
    return a / np.cosh(kappa * x) * np.exp(0.5j * (-g) * a ** 2 * z)


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 1)[0]
    bl = kc.backends()
    store = {}
    for name, prop in bl:
        h = 0.01 if name == "reference" else 0.05
        spp = int(round(ZEND / NSNAP / h))
        for a, g in CASES:
            z, psi = prop(exact(x, 0, a, g).astype(complex), 1, N, L, g, h, spp, NSNAP)
            err = max(oc.l2_rel(p, exact(x, zz, a, g), 1.0) for p, zz in zip(psi, z))
            dN = np.abs([kc.mass(p, L / N) / kc.mass(psi[0], L / N) - 1 for p in psi]).max()
            peak = np.abs(np.abs(psi).max(axis=1) / a - 1).max()
            store[(name, a)] = (z, psi, err)
            print(f"{name:9s} a = {a}, g = {g}: L2 {err:.2e}, |dN/N| {dN:.1e}, peak deviation {peak:.1e}")
            l2lim, nlim, plim = LIMITS[name]
            assert err < l2lim and dN < nlim and peak < plim, (name, a, err, dN, peak)
        # control: without the nonlinearity the sech spreads strongly (guards against a trivially passing comparison)
    z, psi = kc.propagate_reference(exact(x, 0, 1.0, -1.0).astype(complex), 1, N, L, 0.0, 0.05, int(round(ZEND / NSNAP / 0.05)), NSNAP)
    assert oc.l2_rel(psi[-1], exact(x, ZEND, 1.0, -1.0), 1.0) > 0.5, "linear control must diffract"
    plot(x, store, bl)
    kc.finish("Kerr bright soliton", bl, t0)


def plot(x, store, bl):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for a_, (a, g) in zip(ax, CASES):
        m = np.abs(x) < 6
        a_.plot(x[m], np.abs(exact(x, 0, a, g))[m], label="analytic sech (all z)", **oc.ANALYTIC)
        name = bl[-1][0]
        z, psi, err = store[(name, a)]
        a_.plot(x[m][::3], np.abs(psi[-1])[m][::3], "o", ms=3, mfc="none", color="#d1495b", label=f"{name}, z = {z[-1]:.0f}")
        a_.set_title(f"a = {a}, g = {g}")
        a_.set_xlabel("x")
    ax[0].set_ylabel("|A|")
    ax[0].legend(fontsize=8)
    fig.suptitle("Kerr slab: fundamental bright spatial soliton")
    oc.save_fig(fig, "optics_kerr_soliton.png")


if __name__ == "__main__":
    main()

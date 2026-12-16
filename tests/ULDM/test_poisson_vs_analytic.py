"""Test: Propagator_Class.solve_poisson (periodic FFT Poisson solver) against analytic isolated potentials.
Units of the code (use_units=True): kpc, Msun, Gyr, G = sim.G = 4.4985e-6 kpc^3 / (Msun Gyr^2) (astropy value, read from the sim).
Densities: Gaussian sphere (Phi = -G M erf(r / (sqrt2 s)) / r) and Plummer sphere (Phi = -G M / sqrt(r^2 + a^2)), M = 1e9 Msun,
in a periodic box L = 32 kpc >> object size (s = a = 1 kpc), N = 64 and 128.
The solver returns a zero-mean periodic potential, so it equals the isolated one only up to an additive constant (the zero mode is
dropped); the constant is removed by subtracting the mean of (numeric - analytic) over r < L/8 (least-squares best constant).
The remaining difference is the discretisation (aliasing) error plus the lattice-image error, which is ~ G M r^4 / L^5 once the uniform
background is accounted for. The error is measured relative to the potential depth |Phi(0)| inside r < L/8."""

from pathlib import Path
import sys
import io
import contextlib
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from schronos.Classes.Simulation_Class import Simulation_Class

HALF, M, S = 16.0, 1.0e9, 0.6        # half box [kpc], mass [Msun], Gaussian sigma / Plummer radius [kpc] (S = 1.2 dx at N=64: aliasing visible)
L = 2.0 * HALF
TOL = 1.0e-1                          # N=64 (Plummer is under-resolved there: measured ~4e-2)
TOL_FINE = 1.0e-3                     # N=128; both kinds reach the lattice-image floor ~4e-4 (does not shrink with N)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def potential_error(N, kind):
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-HALF, HALF)] * 3, N=N, total_time=1.0, h=0.1, order_of_evolution=2, m_s=1e-22,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
        sim.initialize_simulation()
    G = float(sim.G)
    x = [cp.asarray(g) for g in sim.grids]
    r = cp.sqrt(sum(g ** 2 for g in x))
    if kind == "gauss":
        rho = M / ((2 * np.pi) ** 1.5 * S ** 3) * cp.exp(-r ** 2 / (2 * S ** 2))
        rs = cp.maximum(r, 1e-12)
        exact = -G * M * cp.asarray(erf(cp.asnumpy(rs) / (np.sqrt(2) * S))) / rs
        exact = cp.where(r < 1e-12, -G * M * np.sqrt(2 / np.pi) / S, exact)
    else:
        rho = 3 * M / (4 * np.pi * S ** 3) * (1 + r ** 2 / S ** 2) ** -2.5
        exact = -G * M / cp.sqrt(r ** 2 + S ** 2)
    mass_grid = float(cp.sum(rho)) * sim.dV
    num = sim.propagator.solve_poisson(rho)
    mask = r < L / 8
    # best additive constant over the comparison region (the numeric potential has zero box mean)
    c = float(cp.mean((num - exact)[mask]))
    err = float(cp.max(cp.abs(num - exact - c)[mask])) / (G * M / S)
    # evidence only: radial bins of the numeric / analytic potential and of the error (same constant c as above)
    rn, dn, de = cp.asnumpy(r).ravel(), cp.asnumpy(num - c).ravel(), cp.asnumpy(exact).ravel()
    edges = np.linspace(0.0, HALF, 65)
    idx = np.digitize(rn, edges) - 1
    prof = np.array([(0.5 * (edges[i] + edges[i + 1]), dn[idx == i].mean(), de[idx == i].mean(), np.abs(dn - de)[idx == i].max(), G * M / S)
                     for i in range(64) if np.any(idx == i)])
    return err, mass_grid / M - 1.0, c / (G * M / S), prof


def save_evidence(res):
    """Save radial potential profiles and error vs r (PNG + CSV, tests/ULDM/results/); nothing asserted here."""
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    rows = []
    for j, kind in enumerate(("gauss", "plummer")):
        for N, st in ((64, "-"), (128, "--")):
            prof = res[kind, N][3]
            ax[0, j].plot(prof[:, 0], prof[:, 1], st, label=f"numeric N={N}")
            ax[1, j].semilogy(prof[:, 0], prof[:, 3] / prof[:, 4], st, label=f"max |num - analytic| in bin, N={N}")
            rows += [(kind, N, *p) for p in prof]
        ax[0, j].plot(prof[:, 0], prof[:, 2], "k:", label="analytic (isolated)")
        ax[0, j].set_title(kind)
        ax[0, j].set_ylabel(r"$\Phi$ [kpc$^2$/Gyr$^2$] (constant offset removed)")
        ax[1, j].axvline(L / 8, color="gray", ls=":", label="asserted region r < L/8")
        ax[1, j].set_xlabel("r [kpc]")
        ax[1, j].set_ylabel(r"error / (GM/s)")
        ax[0, j].legend()
        ax[1, j].legend()
    fig.tight_layout()
    fig.savefig(out / "poisson_vs_analytic.png", dpi=120)
    plt.close(fig)
    np.savetxt(out / "poisson_vs_analytic.csv", np.array([(0 if r_[0] == "gauss" else 1, *r_[1:]) for r_ in rows], dtype=float),
               delimiter=",", header="kind(0=gauss,1=plummer),N,r_kpc,phi_numeric,phi_analytic,max_abs_err_kpc2_Gyr-2,GM_over_s_kpc2_Gyr-2", comments="")


def main():
    t0 = time.time()
    res = {}
    for kind in ("gauss", "plummer"):
        for N in (64, 128):
            res[kind, N] = potential_error(N, kind)
            print(f"{kind:8s} N={N:4d}  max rel err (r<L/8, units of GM/s) = {res[kind, N][0]:.3e}   "
                  f"grid mass - 1 = {res[kind, N][1]:+.1e}   offset c = {res[kind, N][2]:+.3e} GM/s")
    save_evidence(res)
    ok = True
    for kind in ("gauss", "plummer"):
        e64, e128 = res[kind, 64][0], res[kind, 128][0]
        good = e64 < TOL and e128 < TOL_FINE and (e128 < 0.2 * e64 or e128 <= 1.05 * e64 and e128 < 5e-4)
        print(f"{kind}: err(64)={e64:.2e} err(128)={e128:.2e} -> {'ok' if good else 'FAIL'}")
        ok &= good
    print(f"runtime {time.time() - t0:.1f} s")
    assert ok, "Poisson solver does not match the analytic potential"
    print("PASS")


if __name__ == "__main__":
    main()

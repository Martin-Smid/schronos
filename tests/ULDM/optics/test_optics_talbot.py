"""Optics test 5: Talbot self-imaging of a periodic grating in the periodic transverse box (1D, grating period d, box L = 4 d).

Mapping: see optics_common.py (k = 1, lambda = 2 pi, z = t). Here the periodicity of the box IS the physics (grating of 4 periods).
Reference (Talbot 1836, Rayleigh 1881; Saleh & Teich sec. 4.1 / Goodman sec. 4.5, derived here): a field with the Fourier series
A(x, 0) = sum_n c_n exp(i q_n x), q_n = 2 pi n / d, evolves under i dA/dz = -(1/2) A'' into
    A(x, z) = sum_n c_n exp(i q_n x - i q_n^2 z / 2)                       (each Fourier component only gets a phase),
the phase of the n-th component is exp(-i 2 pi^2 n^2 z / d^2): all of them are multiples of 2 pi at the Talbot distance
    z_T = d^2 / pi                  (paraxial, k = 1;  general k: z_T = k d^2 / pi = 2 d^2 / lambda),
so A(x, z_T) = A(x, 0) exactly; at z_T / 2 the phase is exp(-i pi n^2) = (-1)^n, i.e. A(x, z_T/2) = A(x + d/2, 0) (image shifted by half a period);
at z_T / 4 the phase is exp(-i pi n^2 / 2) = 1 (n even) or -i (n odd), so A(x, z_T/4) = (1 - i)/2 A(x, 0) + (1 + i)/2 A(x + d/2, 0)
(two superposed copies, the "fractional Talbot image").
Three gratings, the field is the exact Fourier sum (written here, never taken from the solver):
  (i) amplitude cosine  A0 = 1 + 0.8 cos(2 pi x / d)  (3 Fourier terms);
  (ii) finite Fourier series  A0 = sum_{n=0..5} c_n cos(n q x + phi_n) with fixed c_n, phi_n (a non-symmetric, non-trivial profile);
  (iii) pure phase grating  A0 = exp(i 1.5 cos(2 pi x / d)) = sum_n i^n J_n(1.5) exp(i n q x)  (Jacobi-Anger, scipy.special.jv, |n| <= 30), where
        |A0|^2 = 1 everywhere, intensity contrast appears only behind the grating (the textbook phase-grating Talbot effect).
Compared on the carpet z = 0 ... z_T (64 steps): relative L2 error of the complex field, and the Talbot properties of the numerical
field (A(z_T) = A(0), A(z_T/2) = A(0) shifted by d/2 on the grid, quarter image formula). d = 8, N = 256 (dx = 0.125 = d/64: the shift by d/2
is exactly 32 grid points), free propagation (V = 0), h = z_T / 64 (one step per snapshot; free propagation is exact).
Measured (RTX 3070): carpet L2 1.6e-14 (i), 1.6e-14 (ii), 2.7e-14 (iii); Talbot properties 4e-15 ... 2.7e-14; limits 1e-11 (rounding noise).
Figure: tests/ULDM/results/optics/optics_talbot.png (carpet |A|^2(x, z) of the phase grating, analytic and solver, and difference)."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import jv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

D, N = 8.0, 256
L = 4 * D
Q = 2 * np.pi / D
ZT = D ** 2 / np.pi
NSNAP = 64


def series(case):
    """Fourier coefficients {n: c_n} (n from -M..M) of the three gratings."""
    if case == "cosine":
        return {0: 1.0, 1: 0.4, -1: 0.4}
    if case == "series":
        c = {}
        for n, (a, ph) in enumerate(((1.0, 0.0), (0.6, 0.7), (0.35, -1.1), (-0.2, 0.3), (0.1, 2.0), (0.05, -0.4))):
            if n == 0:
                c[0] = c.get(0, 0) + a * np.cos(ph)
            else:
                c[n] = c.get(n, 0) + 0.5 * a * np.exp(1j * ph)
                c[-n] = c.get(-n, 0) + 0.5 * a * np.exp(-1j * ph)
        return c
    if case == "phase":
        return {n: 1j ** n * jv(n, 1.5) for n in range(-30, 31)}
    raise ValueError(case)


def field(c, x, z):
    return sum(cn * np.exp(1j * n * Q * x - 0.5j * (n * Q) ** 2 * z) for n, cn in c.items())


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 1)[0]
    out = {}
    for case in ("cosine", "series", "phase"):
        c = series(case)
        z, psi = oc.run_solver(1, N, L, lambda ax: field(c, ax[0], 0.0), h=ZT / NSNAP, steps_per_snap=1, n_snap=NSNAP)
        ex = np.array([field(c, x, zz) for zz in z])
        err = max(oc.l2_rel(p, e, 1.0) for p, e in zip(psi, ex))
        shift = int(round(D / 2 / (L / N)))             # d/2 in grid points: d = 64 dx -> 32
        assert abs(shift * (L / N) - D / 2) < 1e-12
        e_T = oc.l2_rel(psi[NSNAP], psi[0], 1.0)
        e_half = oc.l2_rel(psi[NSNAP // 2], np.roll(psi[0], -shift), 1.0)               # A(x + d/2, 0)
        quarter = (1 - 1j) / 2 * psi[0] + (1 + 1j) / 2 * np.roll(psi[0], -shift)
        e_q = oc.l2_rel(psi[NSNAP // 4], quarter, 1.0)
        out[case] = (err, e_T, e_half, e_q, z, psi, ex)
        print(f"{case:7s}: carpet L2 {err:.1e}, A(z_T)=A(0) {e_T:.1e}, half-Talbot shifted image {e_half:.1e}, quarter image {e_q:.1e} (wall {oc.run_solver.last_wall:.1f} s)")
        assert err < 1e-11 and e_T < 1e-11 and e_half < 1e-11 and e_q < 1e-11, case
    # the images must be non-trivial: intensity at z_T/2 is NOT the initial one for the cosine grating
    p = out["cosine"][5]
    assert np.abs(np.abs(p[NSNAP // 2]) ** 2 - np.abs(p[0]) ** 2).max() > 0.5, "half-Talbot image is the shifted one, not the same one"
    p = out["phase"][5]
    assert np.abs(np.abs(p[0]) ** 2 - 1).max() < 1e-12 and (np.abs(p[NSNAP // 4]) ** 2).std() > 0.1, "phase grating: contrast only behind the grating"
    plot(x, out)
    print(f"PASS: Talbot effect, 3 gratings ({time.time() - t0:.1f} s)")


def plot(x, out):
    plt = oc.style()
    err, e_T, e_h, e_q, z, psi, ex = out["phase"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    ext = [z[0] / ZT, z[-1] / ZT, x[0] / D, x[-1] / D]
    m = np.abs(x) <= 1.0 * D
    ext = [0, 1, x[m][0] / D, x[m][-1] / D]
    vmax = max(np.abs(ex).max() ** 2, np.abs(psi).max() ** 2)
    for a, arr, ttl in ((ax[0], np.abs(ex) ** 2, "analytic (Fourier sum)"), (ax[1], np.abs(psi) ** 2, "solver")):
        im = a.imshow(arr[:, m].T, origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax, cmap="viridis")
        a.set_title(ttl)
        a.set_xlabel("z / z_T")
    d = ax[2].imshow(np.abs(np.abs(psi) ** 2 - np.abs(ex) ** 2)[:, m].T, origin="lower", aspect="auto", extent=ext, cmap="magma")
    ax[2].set_title("|difference|")
    ax[2].set_xlabel("z / z_T")
    ax[0].set_ylabel("x / d")
    fig.colorbar(im, ax=ax[:2], label="|A|^2", shrink=0.85)
    fig.colorbar(d, ax=ax[2], label="|A|^2 difference", shrink=0.85)
    fig.suptitle("Talbot carpet of a phase grating  exp(i 1.5 cos(2 pi x / d))", y=1.04)
    oc.save_fig(fig, "optics_talbot.png")


if __name__ == "__main__":
    main()

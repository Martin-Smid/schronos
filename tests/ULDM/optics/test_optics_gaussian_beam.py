"""Optics test 1: diffraction of a Gaussian beam in free space (1D slab and 2D transverse), solver vs the textbook formulas.

Mapping paraxial optics <-> Schroedinger (z = t, k = 1, hbar = m = 1): see optics_common.py.
Reference (Saleh & Teich, Fundamentals of Photonics, ch. 3; Siegman, Lasers, ch. 17), amplitude 1/e radius w0, k = 1:
    z_R = k w0^2 / 2,   w(z) = w0 sqrt(1 + (z / z_R)^2),   1/R(z) = z / (z^2 + z_R^2)   (R = z (1 + (z_R/z)^2)),
    on-axis phase (Gouy) = -(d/2) arctan(z / z_R)   with d = number of transverse dimensions
        (d = 1: -1/2 arctan, slab; d = 2: -arctan, the familiar Gouy phase; the sign is that of the solver convention psi ~ e^{-iEt}),
    full field   A(x, z) = (1 + i z/z_R)^(-d/2) exp(-x^2 / (w0^2 (1 + i z / z_R)))   (derived from the free kernel; the Gaussian
    exp(-a x^2) goes to (1 + 2 i a t)^(-1/2) exp(-a x^2 / (1 + 2 i a t)) per dimension, a = 1 / w0^2, 2 a t = z / z_R).
Compared: relative L2 error of the complex field at z = 0 ... 3 z_R, beam width from the second moment of the intensity,
the on-axis phase relative to z = 0, and the curvature 1/R from a parabola fit of the unwrapped phase (window |x| < w/2).
Free propagation is exact in the spectral scheme, so the errors are float rounding. Measured (RTX 3070, N = 256, L = 160, w0 = 4):
L2 3e-15 (1D) / 5e-15 (2D), width 4e-16, Gouy 7e-16, curvature*z_R 4e-16. Limits 1e-12 for all (rounding noise, not a truncation error:
a 3x margin on 1e-15 would be fragile on other GPUs). L = 160: the field of the widest beam (w = 12.6) must vanish at the box edge
(L = 96 gave 2e-7 from periodic wrap-around at 3 z_R, an amplitude, not intensity, criterion).
Figure: tests/ULDM/results/optics/optics_gaussian_beam.png."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

W0, N, L = 4.0, 256, 160.0
ZR = W0 ** 2 / 2          # k = 1
ZS = np.linspace(0, 3 * ZR, 7)


def field(axes, z, dim):
    """Textbook Gaussian beam field A(x, z), amplitude 1 on axis at z = 0."""
    s = 1 + 1j * z / ZR
    r2 = sum(g ** 2 for g in oc.mesh(axes))
    return s ** (-dim / 2) * np.exp(-r2 / (W0 ** 2 * s))


def analyse(dim):
    psi_t, psi = oc.run_solver(dim, N, L, lambda ax: field(ax, 0.0, dim), h=ZS[1], steps_per_snap=1, n_snap=len(ZS) - 1)
    axes = oc.grid_axes(N, L, dim)
    out = {"z": oc.run_solver.last_times, "wall": oc.run_solver.last_wall}
    assert np.allclose(out["z"], ZS)
    c0 = (N // 2,) * dim                       # index of x = 0
    err, wnum, gouy, curv = [], [], [], []
    for j, z in enumerate(ZS):
        ex = field(axes, z, dim)
        err.append(oc.l2_rel(psi[j], ex, 1.0))
        wnum.append(oc.second_moment_width(np.abs(psi[j]) ** 2, axes, 0))
        gouy.append(np.angle(psi[j][c0] / psi[0][c0]))
        # 1/R from a parabola fit of the unwrapped phase along x (y = 0): phase(x) - phase(0) = x^2 / (2 R), k = 1
        line = psi[j][(slice(None),) + (N // 2,) * (dim - 1)]
        w = W0 * np.sqrt(1 + (z / ZR) ** 2)
        m = np.abs(axes[0]) < w / 2
        ph = np.unwrap(np.angle(line[m] / line[N // 2]))
        curv.append(2 * np.polyfit(axes[0][m], ph, 2)[0])
    out.update(err=np.array(err), w=np.array(wnum), gouy=np.array(gouy), curv=np.array(curv))
    return out


def main():
    t0 = time.time()
    res = {d: analyse(d) for d in (1, 2)}
    w_ex = W0 * np.sqrt(1 + (ZS / ZR) ** 2)
    curv_ex = ZS / (ZS ** 2 + ZR ** 2)
    for d, r in res.items():
        gouy_ex = -(d / 2) * np.arctan(ZS / ZR)
        e_w = np.abs(r["w"] / w_ex - 1).max()
        e_g = np.abs(np.angle(np.exp(1j * (r["gouy"] - gouy_ex)))).max()
        e_c = np.abs(r["curv"] - curv_ex).max() * ZR
        print(f"d={d}: L2 {r['err'].max():.1e}, width {e_w:.1e}, Gouy {e_g:.1e}, curvature*zR {e_c:.1e}, wall {r['wall']:.1f} s")
        assert r["err"].max() < 1e-12, f"d={d} L2 error {r['err'].max():.2e}"
        assert e_w < 1e-12 and e_g < 1e-12, f"d={d} width {e_w:.2e} Gouy {e_g:.2e}"
        assert e_c < 1e-12, f"d={d} curvature {e_c:.2e}"
    # the dimension must matter: 1D and 2D Gouy phases differ by a factor 2 (guards against comparing the wrong exponent)
    assert abs(np.arctan(1.0) - (res[2]["gouy"][np.argmin(abs(ZS - ZR))] * -1)) < 1e-9, "2D Gouy phase at z = zR must be pi/4"
    assert abs(res[1]["gouy"][np.argmin(abs(ZS - ZR))] * -1 - np.pi / 8) < 1e-9, "1D Gouy phase at z = zR must be pi/8"
    plot(res)
    print(f"PASS: Gaussian beam in free space, 1D and 2D ({time.time() - t0:.1f} s)")


def plot(res):
    plt = oc.style()
    zf = np.linspace(0, 3 * ZR, 300)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].plot(zf / ZR, W0 * np.sqrt(1 + (zf / ZR) ** 2) / W0, label="analytic", **oc.ANALYTIC)
    ax[1].plot(zf / ZR, -0.5 * np.arctan(zf / ZR), label="analytic 1D", **oc.ANALYTIC)
    ax[1].plot(zf / ZR, -np.arctan(zf / ZR), label="analytic 2D", color="#4c8c4a")
    ax[2].plot(zf / ZR, zf / (zf ** 2 + ZR ** 2) * ZR, label="analytic", **oc.ANALYTIC)
    for d, mk in ((1, "o"), (2, "s")):
        r = res[d]
        ax[0].plot(r["z"] / ZR, r["w"] / W0, mk, color="#d1495b", mfc="none", label=f"solver {d}D")
        ax[1].plot(r["z"] / ZR, r["gouy"], mk, color="#d1495b", mfc="none", label=f"solver {d}D")
        ax[2].plot(r["z"] / ZR, r["curv"] * ZR, mk, color="#d1495b", mfc="none", label=f"solver {d}D")
    for a, yl in zip(ax, ("w(z) / w0", "on-axis phase (rad)", "z_R / R(z)")):
        a.set_xlabel("z / z_R")
        a.set_ylabel(yl)
        a.legend()
    fig.suptitle("Gaussian beam in free space: width, Gouy phase, curvature")
    oc.save_fig(fig, "optics_gaussian_beam.png")


if __name__ == "__main__":
    main()

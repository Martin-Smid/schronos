"""Optics test 3: a thin lens focusing a Gaussian beam: focal shift, waist and the whole field, 1D (cylindrical lens / slab) and 2D.

Mapping: see optics_common.py (k = 1, z = t). A thin lens of focal length f multiplies the field by exp(-i k x^2 / (2 f)).
Reference (Saleh & Teich ch. 3.2 and 2.4; Siegman ch. 20: Gaussian beam through a thin lens), derived here: after the lens the field is
exp(-a x^2) with a = 1/w0^2 + i/(2 f) (k = 1, z_R = w0^2/2), and free propagation of exp(-a x^2) gives
    A(x, z) = (1 + 2 i a z)^(-d/2) exp(-a x^2 / (1 + 2 i a z))     (d = number of transverse dimensions, as in test 1),
    w(z)^2 = 1 / Re[a / (1 + 2 i a z)]  (a quadratic polynomial in z: w^2 = w_f^2 + 4 (z - z_f)^2 / w_f^2),
    focus (flat phase front, minimal width):  z_f = f / (1 + (f/z_R)^2),   waist  w_f = w0 / sqrt(1 + (z_R/f)^2),
    peak intensity on the axis at the focus relative to z = 0:  (w0 / w_f)^d.
The solver values are obtained WITHOUT any assumption on the functional form beyond the polynomial: w^2(z) from the second moment of the
numerical intensity is fitted by a quadratic (exact for a Gaussian beam), and z_f, w_f are read from its vertex. Compared: z_f, w_f,
the relative L2 error of the complex field at all snapshots, and the peak intensity (w0 / w_f)^d.
f = 4, 16 in 1D and f = 8 in 2D, w0 = 4 (z_R = 8): focal shifts z_f / f = 0.80 (f = 4), 0.50 (f = 8), 0.20 (f = 16) (the focus lies much closer than f).
Free propagation after the lens is exact in the spectral scheme: measured errors are float rounding (z_f, w_f relative 1e-15..1e-14,
L2 of the field 3e-14), limits 1e-10 (the quadratic fit amplifies rounding slightly) and 1e-12 for L2. If the sampled lens phase were
aliased (gradient x/f above pi/dx where the field is not negligible) the L2 error would jump to ~1e-3, so this also guards the grid.
Figure: tests/ULDM/results/optics/optics_thin_lens.png (width w(z) behind the lens and the focal shift z_f / f vs f)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

W0 = 4.0
ZR = W0 ** 2 / 2
L = 160.0
NZ, ZMAX = 40, 8.0


def a_param(f):
    return 1 / W0 ** 2 + 1j / (2 * f)


def field(axes, z, f, dim):
    a = a_param(f)
    s = 1 + 2j * a * z
    r2 = sum(g ** 2 for g in oc.mesh(axes))
    return s ** (-dim / 2) * np.exp(-a * r2 / s)


def width_exact(z, f):
    a = a_param(f)
    return np.sqrt(1 / np.real(a / (1 + 2j * a * z)))


def run(f, dim, N):
    axes = oc.grid_axes(N, L, dim)
    z, psi = oc.run_solver(dim, N, L, lambda ax: field(ax, 0.0, f, dim) * 1.0, h=ZMAX / NZ, steps_per_snap=1, n_snap=NZ)
    # the lens itself: the initial field is the lens phase times the Gaussian, built here (field(...,0) already contains it
    # through a = 1/w0^2 + i/(2 f)); build it independently as a check
    r2 = sum(g ** 2 for g in oc.mesh(axes))
    assert np.abs(np.exp(-r2 / W0 ** 2) * np.exp(-1j * r2 / (2 * f)) - field(axes, 0.0, f, dim)).max() < 1e-14
    w = np.array([oc.second_moment_width(np.abs(p) ** 2, axes, 0) for p in psi])
    c2, c1, c0 = np.polyfit(z, w ** 2, 2)
    zf = -c1 / (2 * c2)
    wf = np.sqrt(c0 - c1 ** 2 / (4 * c2))
    err = max(oc.l2_rel(p, field(axes, zz, f, dim), 1.0) for p, zz in zip(psi, z))
    peak = np.abs(psi[(slice(None),) + (N // 2,) * dim]) ** 2
    return dict(z=z, w=w, zf=zf, wf=wf, err=err, peak=peak.max() / peak[0], wall=oc.run_solver.last_wall)


def main():
    t0 = time.time()
    res = {}
    for dim, f, N in ((1, 4.0, 512), (1, 16.0, 512), (2, 8.0, 256)):
        r = run(f, dim, N)
        zf_ex = f / (1 + (f / ZR) ** 2)
        wf_ex = W0 / np.sqrt(1 + (ZR / f) ** 2)
        e_z, e_w = abs(r["zf"] / zf_ex - 1), abs(r["wf"] / wf_ex - 1)
        res[(dim, f)] = (r, zf_ex, wf_ex)
        print(f"d={dim} f={f:4.1f}: z_f {r['zf']:.5f} (exact {zf_ex:.5f}, rel {e_z:.1e}), w_f {r['wf']:.5f} (exact {wf_ex:.5f}, rel {e_w:.1e}), "
              f"L2 {r['err']:.1e}, wall {r['wall']:.1f} s")
        assert e_z < 1e-10 and e_w < 1e-10, f"focus: z_f rel {e_z:.1e}, w_f rel {e_w:.1e}"
        assert r["err"] < 1e-12, f"L2 {r['err']:.2e}"
        # peak on-axis intensity over the snapshots relative to z = 0, against the exact on-axis intensity at the same z
        # (the snapshot grid 0.2 does not hit z_f, so the continuous value (w0 / w_f)^d is an upper bound for it)
        pk_ex = np.array([np.abs(field(oc.grid_axes(N, L, dim), q, f, dim)[(N // 2,) * dim]) ** 2 for q in r["z"]])
        assert abs(r["peak"] / (pk_ex.max() / pk_ex[0]) - 1) < 1e-10 and r["peak"] <= (W0 / wf_ex) ** dim * (1 + 1e-12), "peak intensity"
    plot(res)
    print(f"PASS: thin lens focusing of a Gaussian beam, 1D and 2D ({time.time() - t0:.1f} s)")


def plot(res):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    zz = np.linspace(0, ZMAX, 300)
    cols = {4.0: "#1f3b73", 8.0: "#4c8c4a", 16.0: "#b5651d"}
    for (dim, f), (r, zf, wf) in res.items():
        if dim == 1:
            ax[0].plot(zz, width_exact(zz, f) / W0, color=cols[f], label=f"analytic f = {f:g}")
            ax[0].plot(r["z"][::2], r["w"][::2] / W0, "o", ms=3, mfc="none", color="#d1495b")
        else:
            ax[0].plot(r["z"][::2], r["w"][::2] / W0, "s", ms=3, mfc="none", color="#7a3e9d", label="solver 2D, f = 8")
    ax[0].plot([], [], "o", mfc="none", color="#d1495b", label="solver 1D")
    ax[0].set_xlabel("z behind the lens")
    ax[0].set_ylabel("w(z) / w0")
    ax[0].legend(fontsize=8)
    fs = np.linspace(2, 40, 200)
    ax[1].plot(fs / ZR, 1 / (1 + (fs / ZR) ** 2), label="analytic  z_f / f = 1 / (1 + (f/z_R)^2)", **oc.ANALYTIC)
    for (dim, f), (r, zf, wf) in res.items():
        ax[1].plot(f / ZR, r["zf"] / f, "o" if dim == 1 else "s", mfc="none", color="#d1495b", label="solver" if (dim, f) == (1, 4.0) else None)
    ax[1].set_xlabel("f / z_R")
    ax[1].set_ylabel("z_f / f")
    ax[1].legend(fontsize=8)
    fig.suptitle("Thin lens and a Gaussian beam: waist and focal shift")
    oc.save_fig(fig, "optics_thin_lens.png")


if __name__ == "__main__":
    main()

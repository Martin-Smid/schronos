"""Far-field ringing of the filtered CIC particle-mesh force on large periodic grids, axial pairs (worst case), Ewald reference.

Standalone (NumPy, SciPy, CuPy; no SCHRONOS import). dx = 1, G = M = 1, L = N dx. The pair kernel (CIC deposit and interpolation, isotropic Gaussian filter
W(k)^2 = exp(-sigma^2 k^2) on source and receiver, spectral derivative with the Nyquist plane of its own axis set to zero, continuum Green function) is evaluated
only on the lines that an axial pair needs: for a pair separated along x, the CIC stencils reach the kernel at (m_x, |m_y| <= 1, |m_z| <= 1). For every k_x the
(k_y, k_z) plane is summed (O(N^2) memory), then one 1D inverse FFT gives the x dependence. Pairs: separations 3 dx ... L/4 (even and odd), exactly on nodes
(the worst axial case) and at several subcell offsets. Reference: Ewald sum of the periodic point-mass force; the ratio to the isolated Newton force is printed
for a few separations as well.
Run:  python tests/ULDM/study_axial_ringing.py [N ...]   (default 64 128 256 512; add 1024 if the GPU memory and time allow;
set SCHRONOS_STUDY_OUT=<folder> to write axial_ringing.csv)"""
import csv
import os
import sys

import cupy as cp
import numpy as np
from scipy.special import erfc

SIGMAS = (0.0, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0)
OFFSETS = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.37, 0.11, 0.83), (0.0, 0.5, 0.0), (0.3, 0.0, 0.7)]


def axial_lines(N, sigma):
    """F_x(m_x; |m_y|, |m_z|) of a unit source at the node (0,0,0) for |m_y|, |m_z| in {0, 1}: array (2, 2, N)."""
    k = cp.asarray(2 * np.pi * np.fft.fftfreq(N))
    ky2 = k[:, None] ** 2 + k[None, :] ** 2
    cy = [cp.ones_like(k), cp.cos(k)]
    c2 = [[cy[a][:, None] * cy[b][None, :] for b in (0, 1)] for a in (0, 1)]
    S = cp.zeros((2, 2, N))
    for ix in range(N):
        kx = k[ix]
        k2 = kx ** 2 + ky2
        if ix == 0:
            k2[0, 0] = 1.0                                            # the zero mode is removed below; never used as a filter exponent
        a = -4 * np.pi * cp.exp(-sigma ** 2 * (kx ** 2 + ky2)) / k2    # W(0) = 1: the filter uses the true k^2
        if ix == 0:
            a[0, 0] = 0.0
        for p in (0, 1):
            for q in (0, 1):
                S[p, q, ix] = (a * c2[p][q]).sum()
    kxd = np.asarray(k.get())
    kxd = np.where(np.abs(np.abs(kxd) - np.pi) < 1e-9, 0.0, kxd)      # Nyquist of the derivative axis
    c = -1j * cp.asarray(kxd)[None, None, :] * S
    return cp.asnumpy(cp.fft.ifft(c, axis=2).real) / N ** 2


def axial_force(F, N, r, off):
    """Acceleration along +x of a particle at x1 on a particle at x1 + r (integer r), CIC, offsets off = (fx, fy, fz)."""
    fx, fy, fz = off
    wy = (1 - fy) ** 2 + fy ** 2, 2 * fy * (1 - fy)           # weights of |m_y| = 0, 1
    wz = (1 - fz) ** 2 + fz ** 2, 2 * fz * (1 - fz)
    pairs = [(-r, (1 - fx) ** 2), (-r - 1, (1 - fx) * fx), (1 - r, fx * (1 - fx)), (-r, fx ** 2)]
    total = 0.0
    for p in (0, 1):
        for q in (0, 1):
            total += wy[p] * wz[q] * sum(w * F[p, q, m % N] for m, w in pairs)
    return total


def ewald_axis(r, N):
    L = float(N)
    alpha = 5.6 / L
    img = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], float) * L
    kv = np.array([(i, j, k) for i in range(-8, 9) for j in range(-8, 9) for k in range(-8, 9) if (i, j, k) != (0, 0, 0)], float) * 2 * np.pi / L
    kw = np.exp(-(kv ** 2).sum(1) / (4 * alpha ** 2)) / (kv ** 2).sum(1)
    out = []
    for rr in r:
        d = np.array([float(rr), 0.0, 0.0])
        v = d[None] + img
        n = np.linalg.norm(v, axis=1)
        f = (erfc(alpha * n) + 2 * alpha * n / np.sqrt(np.pi) * np.exp(-(alpha * n) ** 2)) / n ** 3
        out.append(((f[:, None] * v).sum(0) + 4 * np.pi / L ** 3 * ((kw * np.sin(kv @ d)) @ kv))[0])
    return np.array(out)


def main(grids):
    rows = []
    for N in grids:
        rs = np.arange(3, N // 4 + 1)
        ref = ewald_axis(rs, N)
        print(f"\nN = {N}: axial pairs r = 3 ... {N // 4} dx; ratio a_x / Ewald, worst over r >= 8 (all offsets) and on nodes")
        print("  sigma   near r=3,4,6 on nodes | r=8..L/4: node pairs [min,max]  all offsets [min,max]  | sign flips of the node ratio between neighbouring r (max |dr|)")
        for sigma in SIGMAS:
            F = axial_lines(N, sigma)
            ratio = {off: np.array([axial_force(F, N, int(r), off) for r in rs]) / ref for off in OFFSETS}
            node = ratio[OFFSETS[0]]
            far = rs >= 8
            for oi, off in enumerate(OFFSETS):
                rows += [(N, sigma, oi, *off, int(r), float(q), float(q * ref[i] * r ** 2)) for i, (r, q) in enumerate(zip(rs, ratio[off]))]
            allv = np.concatenate([ratio[o][far] for o in OFFSETS])
            print(f"  {sigma:4.2f}   {node[0]:.3f} {node[1]:.3f} {node[3]:.3f} | [{node[far].min():.3f},{node[far].max():.3f}]  [{allv.min():.3f},{allv.max():.3f}]  | {np.abs(np.diff(node[far])).max():.3f}")
            if N >= 512 and sigma:
                newton = {int(r): node[int(r) - 3] * ref[int(r) - 3] * r ** 2 for r in (64, 65, 128, 129) if r <= N // 4}
                print("          ratio to the isolated Newton force on nodes: " + "  ".join(f"r={k}: {v:.3f}" for k, v in newton.items()))


    out = os.environ.get("SCHRONOS_STUDY_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "axial_ringing.csv"), "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["N", "sigma_dx", "offset_index", "off_x", "off_y", "off_z", "r_dx", "ratio_to_ewald", "ratio_to_isolated_newton"])
            writer.writerows(rows)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [64, 128, 256, 512])

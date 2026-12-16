"""Optics test 4: GRIN (parabolic-index) fibre = harmonic oscillator: Hermite-Gauss mode, centroid oscillation and self-imaging.

Mapping: see optics_common.py (k = 1, z = t). Parabolic index n(x) = n0 (1 - Omega^2 x^2 / (2 k^2)) gives V = -k dn/n0 = Omega^2 x^2 / 2
(the solver's oscillator, i.e. the fibre "gradient constant" is Omega, the ray period is 2 pi / Omega). The solver's harmonic oscillator
is also covered by tests/ULDM/test_lho_analytic.py (1D/2D/3D, N-dependence); this test adds the optics-specific statements only and is
therefore short. Independent references (textbook: Saleh & Teich sec. 1.3 / 3.1 "GRIN medium", Griffiths QM ch. 2; Mehler kernel):
  (a) Hermite-Gauss mode n = 3 (1D, Omega = 0.8): A = phi_3(x) exp(-i Omega (n + 1/2) z) with phi_n = (Omega/pi)^(1/4) (2^n n!)^(-1/2)
      H_n(sqrt(Omega) x) exp(-Omega x^2 / 2): |A|^2 stationary and the modal phase rate Omega (n + 1/2);
  (b) Ehrenfest theorem (exact for a quadratic V for ANY beam): <x_i>(z) = x0_i cos(Omega_i z) + (q0_i / Omega_i) sin(Omega_i z), with
      x0 = <x>, q0 = <q> (mean transverse wave number) of the launched beam; asymmetric tilted 2D beam, anisotropic (Omega_x, Omega_y) = (0.8, 1.6);
  (c) self-imaging (U(z) = exp(-i H z), eigenvalues Omega (n + 1/2)): at z = T = 2 pi / Omega every mode gets exp(-i 2 pi (n + 1/2)) = -1, so
      A(T) = (-1)^d A(0) for ANY launched beam; at z = T / 2 the mode phase is exp(-i pi (n + 1/2)) = (-i)(-1)^n, i.e. A(T/2, x) = (-i)^d A(0, -x)
      (inverted image, since (-1)^n is the parity of the mode). 2D: Omega_y = 2 Omega_x, so T = 2 pi / Omega_x is m_x = 1 periods of x and m_y = 2 of y;
      per axis the phase at z = T is (-1)^m and at T/2 it is (-i)^m (-1)^{m n} (an inversion of that axis only if m is odd).
      The code evaluates these factors from m_i directly (see exact_images) instead of the prose.
Solver: order 4, h = T/96, N = 96, L = 24 (2D 96^2). Measured (RTX 3070): HG3 L2 2.1e-7 (intensity 8e-8, phase 8e-8), centroid error 6.6e-7,
images at T and T/2: 1.1e-6 and 5.5e-7; halving h reduces the image error by 16.0 (order 4). (N = 64 gave 4e-5 independent of h: the
asymmetric beam is not resolved with dx = 0.375; resolution, not the scheme.) Limits 3x the measured: HG L2 6e-7 / intensity 3e-7 / phase 3e-7,
centroid 2e-6, images 3.5e-6. Figure: tests/ULDM/results/optics/optics_grin_fibre.png (centroid
trajectory of the 2D beam and the HG3 intensity at z = 0 and T/2)."""
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermval
from math import factorial

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

N, L = 96, 24.0


def hg(x, n, om):
    c = np.zeros(n + 1)
    c[n] = 1
    return (om / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n)) * hermval(np.sqrt(om) * x, c) * np.exp(-om * x ** 2 / 2)


def potential(oms):
    return lambda g: sum(0.5 * w ** 2 * gi ** 2 for w, gi in zip(oms, g))


def beam2d(ax):
    """Asymmetric tilted beam (not an eigenmode, no symmetry)."""
    X, Y = np.meshgrid(*ax, indexing="ij")
    return (np.exp(-((X - 1.2) ** 2 + (Y + 0.8) ** 2) / 2 + 0.7j * X - 0.5j * Y)
            + 0.5 * np.exp(-((X + 1.5) ** 2) / 1.4 - ((Y - 1.0) ** 2) / 0.8 + 0.3j * Y))


def main():
    t0 = time.time()
    out = {}
    # (a) Hermite-Gauss mode, 1D
    om, n = 0.8, 3
    T = 2 * np.pi / om
    ax1 = oc.grid_axes(N, L, 1)
    z, psi = oc.run_solver(1, N, L, lambda a: hg(a[0], n, om).astype(complex), h=T / 96, steps_per_snap=6, n_snap=16,
                           V_func=potential([om]))
    ex = np.array([hg(ax1[0], n, om) * np.exp(-1j * om * (n + 0.5) * zz) for zz in z])
    e_hg = max(oc.l2_rel(p, e, 1.0) for p, e in zip(psi, ex))
    e_I = max(np.abs(np.abs(p) ** 2 - np.abs(psi[0]) ** 2).max() for p in psi)
    ovl = np.array([np.sum(np.conj(psi[0]) * p) for p in psi]) / np.sum(np.abs(psi[0]) ** 2)
    e_rate = np.abs(np.unwrap(np.angle(ovl)) + om * (n + 0.5) * z).max()
    out["HG3"] = e_hg
    print(f"(a) HG3: L2 {e_hg:.1e}, max |I - I0| {e_I:.1e}, phase vs -Omega (n+1/2) z {e_rate:.1e} (wall {oc.run_solver.last_wall:.1f} s)")
    assert e_hg < 6e-7 and e_I < 3e-7 and e_rate < 3e-7, "Hermite-Gauss mode"
    # (b), (c): 2D anisotropic asymmetric beam
    oms = (0.8, 1.6)
    T = 2 * np.pi / oms[0]
    ax = oc.grid_axes(N, L, 2)
    z, psi = oc.run_solver(2, N, L, beam2d, h=T / 96, steps_per_snap=6, n_snap=16, V_func=potential(oms))
    dV = (L / N) ** 2
    X, Y = np.meshgrid(*ax, indexing="ij")
    qx = np.fft.fftfreq(N, d=L / N) * 2 * np.pi
    def moments(p):
        I = np.abs(p) ** 2
        m = I.sum()
        c = [(I * X).sum() / m, (I * Y).sum() / m]
        pk = np.fft.fft2(p)
        Ik = np.abs(pk) ** 2
        q = [(Ik * qx[:, None]).sum() / Ik.sum(), (Ik * qx[None, :]).sum() / Ik.sum()]
        return c, q
    c0, q0 = moments(psi[0])
    cen = np.array([moments(p)[0] for p in psi])
    cen_ex = np.array([[c0[i] * np.cos(oms[i] * zz) + q0[i] / oms[i] * np.sin(oms[i] * zz) for i in range(2)] for zz in z])
    e_c = np.abs(cen - cen_ex).max()
    print(f"(b) centroid (Ehrenfest) max error {e_c:.1e} (amplitude of the oscillation {np.abs(cen_ex).max():.2f}; wall {oc.run_solver.last_wall:.1f} s)")
    assert e_c < 2e-6, "centroid"
    assert np.abs(cen_ex).max() > 1.0 and abs(cen[8, 0] - cen_ex[8, 0]) < 2e-6
    # exact images: A(T) and A(T/2) from the eigenvalue phases per axis (m_i = Omega_i T / (2 pi) = (1, 2))
    m = [oms[i] * T / (2 * np.pi) for i in range(2)]
    img_T = np.prod([(-1.0) ** round(mi) for mi in m])          # exp(-i 2 pi m (n + 1/2)) = (-1)^m for every n
    a0 = psi[0]
    e_T = oc.l2_rel(psi[16], img_T * a0, dV)
    # T/2: exp(-i pi m (n + 1/2)) = (-i)^m (-1)^{m n}: m odd -> parity of mode n, i.e. inversion of that axis; m even -> factor (-1)^{m/2}
    f_half, flip = 1.0 + 0j, []
    for mi in m:
        mi = round(mi)
        f_half *= (-1j) ** mi
        if mi % 2 == 1:
            flip.append(True)
        else:
            flip.append(False)
    img = a0
    for i, fl in enumerate(flip):
        if fl:
            img = np.flip(np.roll(img, -(N // 2), axis=i), axis=i)
            img = np.roll(img, N // 2 + 1, axis=i)     # x -> -x on the grid x_j = -L/2 + j dx (index j -> N - j)
    e_half = oc.l2_rel(psi[8], f_half * img, dV)
    out.update(centroid=e_c, T=e_T, half=e_half)
    print(f"(c) self-imaging: |A(T) - (+-1) A(0)| {e_T:.1e}, inverted image at T/2 {e_half:.1e}")
    assert e_T < 3.5e-6 and e_half < 3.5e-6, "self-imaging"
    # order 4: halving h must reduce the image error by ~16 (the error is the time discretisation, not a wrong exact image)
    z2, psi2 = oc.run_solver(2, N, L, beam2d, h=T / 192, steps_per_snap=12, n_snap=16, V_func=potential(oms))
    e_T2 = oc.l2_rel(psi2[16], img_T * a0, dV)
    print(f"    h/2: error at T {e_T2:.1e} (ratio {e_T / e_T2:.1f}, order 4 -> 16)")
    assert 10 < e_T / e_T2 < 24, "order-4 convergence of the self-imaging error"
    plot(z, cen, cen_ex, ax1[0], hg, om, n)
    print(f"PASS: GRIN fibre = harmonic oscillator: HG mode, centroid, self-imaging ({time.time() - t0:.1f} s)")


def plot(z, cen, cen_ex, x, hg, om, n):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    zz = np.linspace(0, z[-1], 400)
    for i, (col, lab) in enumerate((("#1f3b73", "x"), ("#4c8c4a", "y"))):
        ax[0].plot(z, cen_ex[:, i], color=col, label=f"analytic <{lab}>")
        ax[0].plot(z, cen[:, i], "o", ms=4, mfc="none", color="#d1495b", label="solver" if i == 0 else None)
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("beam centroid")
    ax[0].legend(fontsize=8)
    ax[1].plot(x, hg(x, n, om) ** 2, label="analytic |HG3|^2 (all z)", **oc.ANALYTIC)
    ax[1].set_xlim(-8, 8)
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("intensity")
    ax[1].legend(fontsize=8)
    fig.suptitle("Parabolic-index fibre (harmonic oscillator)")
    oc.save_fig(fig, "optics_grin_fibre.png")


if __name__ == "__main__":
    main()

"""Optics test 2: Fresnel diffraction of a 1D slit (top hat of half-width a) at Fresnel numbers N_F = 8, 4, 2, 0.5.

Mapping: see optics_common.py (k = 1, lambda = 2 pi, z = t). 1D = slit / slab geometry.
Reference (Born & Wolf, Principles of Optics, sec. 8.7; Goodman, Introduction to Fourier Optics, sec. 4.5), derived here from the free kernel
K(x, z) = (2 pi i z)^(-1/2) exp(i x^2 / (2 z)) (k = 1):
    A(x, z) = e^{-i pi/4} / sqrt(2) * [ (C(s2) - C(s1)) + i (S(s2) - S(s1)) ],   s1,2 = (-+a - x) / sqrt(pi z),
    C(s) + i S(s) = int_0^s exp(i pi t^2 / 2) dt  (scipy.special.fresnel, argument convention pi t^2 / 2),   |A|^2 = (dC^2 + dS^2) / 2,
    Fresnel number N_F = a^2 / (lambda z) = a^2 / (2 pi z).
Sharp edge (Gibbs / sampling): a sampled top hat is not band-limited, its sinc tail is aliased by the grid and the periodic images of
the open-space solution do not decay (|K| = const). Measured earlier (N = 4096, dx = 1/32, a on a half-integer grid, reference = sum of 41
periodic images of the Fresnel solution): the solver differs from the continuum sharp-slit solution by 8e-3 ... 1.1e-2 (relative L2
of |A|^2 in the band 1.5 a), i.e. the sampled discontinuity, not the propagation, limits the agreement. The tested aperture is
therefore the top hat with Gaussian-smoothed edges (sigma_e = 0.25, much smaller than the Fresnel scale sqrt(2 pi z) >= 1.8):
A0 = top hat (x) Gaussian(sigma_e). Propagation commutes with the convolution, so the reference is the Fresnel-integral solution
of the SHARP slit convolved with the same Gaussian on an independent 8x finer grid (no periodic images needed: the smoothed
far field decays as exp(-(x/z)^2 sigma_e^2 / 2)). The intensity is compared in the band |x| < 1.5 a and on the whole box.
Measured (N = 2048, L = 128, a = 5, sigma_e = 0.25), relative L2 of |A|^2 in the band: 7e-6 (N_F = 8), 6e-6 (4), 5e-6 (2), 1.5e-5 (0.5);
complex amplitude 6e-6, 5e-6, 5e-6, 1.3e-5. Limit 5e-5 (about 3x the maximum). The edge smoothing itself changes |A|^2 by 1e-2 ... 9e-2
relative to the sharp slit (printed, so the test would see a wrong aperture). Figure: tests/ULDM/results/optics/optics_fresnel_slit.png."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import fresnel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

N, L = 2048, 128.0
DX = L / N
A_HALF = 5.0
SIGMA_E = 0.25
FINE = 8
NF = {1: 8.0, 2: 4.0, 4: 2.0, 16: 0.5}       # snapshot index -> Fresnel number
DZ = A_HALF ** 2 / (2 * np.pi * 8.0)          # snapshot spacing: z_j = j DZ gives N_F = 8 / j


def slit_open(x, z, a):
    s1 = (-a - x) / np.sqrt(np.pi * z)
    s2 = (a - x) / np.sqrt(np.pi * z)
    S2, C2 = fresnel(s2)
    S1, C1 = fresnel(s1)
    return np.exp(-1j * np.pi / 4) / np.sqrt(2) * ((C2 - C1) + 1j * (S2 - S1))


def slit_smoothed(z):
    """Reference on the solver grid: sharp-slit Fresnel solution convolved with the edge Gaussian, computed on a FINE times finer grid."""
    from scipy.signal import fftconvolve
    nf = N * FINE
    xf = -L / 2 + (L / nf) * np.arange(nf)
    sharp = slit_open(xf, z, A_HALF)
    h = L / nf
    u = np.arange(-10 * SIGMA_E, 10 * SIGMA_E + h / 2, h)
    g = np.exp(-u ** 2 / (2 * SIGMA_E ** 2))
    g /= g.sum()
    sm = fftconvolve(sharp, g, mode="same")
    return sm[::FINE], sharp[::FINE]


def main():
    t0 = time.time()
    axes = oc.grid_axes(N, L, 1)
    x = axes[0]
    xf = -L / 2 + (L / (N * FINE)) * np.arange(N * FINE)
    g = np.exp(-np.arange(-10 * SIGMA_E, 10 * SIGMA_E + L / (N * FINE) / 2, L / (N * FINE)) ** 2 / (2 * SIGMA_E ** 2))
    from scipy.signal import fftconvolve
    hat = np.where(np.isclose(np.abs(xf), A_HALF), 0.5, (np.abs(xf) < A_HALF).astype(float))   # half weight on the edge samples: width exactly 2a
    A0 = fftconvolve(hat.astype(complex), g / g.sum(), mode="same")[::FINE]     # smoothed aperture on the grid
    psi0 = lambda ax: A0
    n_snap = 16
    z, psi = oc.run_solver(1, N, L, psi0, h=DZ, steps_per_snap=1, n_snap=n_snap)
    band = np.abs(x) < 1.5 * A_HALF
    out, sharp_err = {}, {}
    for j, nf in NF.items():
        assert abs(A_HALF ** 2 / (2 * np.pi * z[j]) - nf) < 1e-9
        ex, sharp = slit_smoothed(z[j])
        e_sharp = np.linalg.norm((np.abs(psi[j]) ** 2 - np.abs(sharp) ** 2)[band]) / np.linalg.norm(np.abs(sharp[band]) ** 2)
        Ie, In = np.abs(ex) ** 2, np.abs(psi[j]) ** 2
        e_band = np.linalg.norm((In - Ie)[band]) / np.linalg.norm(Ie[band])
        e_all = np.linalg.norm(In - Ie) / np.linalg.norm(Ie)
        e_amp = np.linalg.norm((psi[j] - ex)[band]) / np.linalg.norm(ex[band])
        out[nf] = (e_band, e_all, e_amp, z[j], Ie, In)
        sharp_err[nf] = e_sharp
        print(f"N_F = {nf:4.1f} (z = {z[j]:.3f}): rel. L2 of |A|^2 in the band {e_band:.2e}, whole box {e_all:.2e}, complex amplitude in the band {e_amp:.2e}, effect of the smoothing vs sharp slit {e_sharp:.2e}")
    worst = max(v[0] for v in out.values())
    worst_amp = max(v[2] for v in out.values())
    assert worst < 5e-5, f"intensity error {worst:.2e}"
    assert worst_amp < 5e-5, f"amplitude error {worst_amp:.2e}"
    plot(x, out)
    print(f"PASS: Fresnel diffraction of a slit at N_F = 8, 4, 2, 0.5 ({time.time() - t0:.1f} s)")


def plot(x, out):
    plt = oc.style()
    fig, ax = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
    for a, (nf, (e_band, e_all, e_amp, zz, Ie, In)) in zip(ax, out.items()):
        m = np.abs(x) < 2.0 * A_HALF
        a.plot(x[m] / A_HALF, Ie[m], label="analytic (Fresnel integrals)", **oc.ANALYTIC)
        a.plot(x[m][::6] / A_HALF, In[m][::6], "o", ms=2.5, color="#d1495b", label="solver")
        a.set_title(f"N_F = {nf:g}, z = {zz:.2f}")
        a.set_xlabel("x / a")
    ax[0].set_ylabel("|A|^2")
    ax[0].legend(fontsize=8)
    fig.suptitle("Fresnel diffraction of a slit of half-width a (smoothed edges)", y=1.08)
    oc.save_fig(fig, "optics_fresnel_slit.png")


if __name__ == "__main__":
    main()

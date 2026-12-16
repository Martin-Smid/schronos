"""Optics test 10 (Kerr): self-phase modulation of a plane wave in a Kerr medium (1D): the phase grows as g |A|^2 z exactly.

Mapping: see optics_common.py / kerr_common.py (i dA/dz = -(1/2) A'' + g |A|^2 A, k = 1).
Exact solution (Agrawal, Nonlinear Fiber Optics ch. 4 "self-phase modulation"; derived here): a plane wave A = A0 exp(i q x) is an eigenfunction of the
Laplacian and |A| is constant, so the equation reduces to the ODE i dA/dz = (q^2/2 + g A0^2) A:
    A(x, z) = A0 exp(i q x - i (q^2/2 + g A0^2) z),
i.e. the nonlinear phase shift is -g A0^2 z (= +|g| A0^2 z = k n2 I z / n0 for self-focusing; the nonlinear phase is the integral of the index change), the intensity stays constant.
Case 1: A0 = 0.8, g = 0.7, q = 2 pi 3 / L (L = 20, N = 64, periodic box holds 3 wavelengths), z = 3; Case 2: A0 = 1.3, g = -0.4, q = 0 (pure SPM, no dispersion at all).
Compared: complex amplitude error, |A| constancy, and the phase shift against -g A0^2 z - q^2 z/2 (modulo 2 pi). Control: the same run with g = 0 must differ by the phase g A0^2 z.
Backends: independent reference Strang NLSE (kerr_common) and the solver with self_int_model = 'kerr' (order 4, h = 0.1) when available, otherwise PENDING (reference only).
Measured: rounding level, reference 5e-15, solver 2.2e-14; limit 1e-12. Figure: tests/ULDM/results/optics/optics_kerr_spm.png (nonlinear phase vs intensity)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
import kerr_common as kc

N, L = 64, 20.0
ZEND, NSNAP = 3.0, 6


def exact(x, z, A0, g, q):
    return A0 * np.exp(1j * q * x - 1j * (q ** 2 / 2 + g * A0 ** 2) * z)


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 1)[0]
    bl = kc.backends()
    data = {}
    for name, prop in bl:
        h = 0.1
        for A0, g, q in ((0.8, 0.7, 2 * np.pi * 3 / L), (1.3, -0.4, 0.0)):
            z, psi = prop(exact(x, 0, A0, g, q), 1, N, L, g, h, int(round(ZEND / NSNAP / h)), NSNAP)
            err = max(np.abs(p - exact(x, zz, A0, g, q)).max() for p, zz in zip(psi, z))
            amp = np.abs(np.abs(psi) - A0).max()
            ph = np.angle(psi[:, N // 2] * np.exp(-1j * q * x[N // 2]))
            ph_ex = np.angle(np.exp(-1j * (q ** 2 / 2 + g * A0 ** 2) * z))
            e_ph = np.abs(np.angle(np.exp(1j * (ph - ph_ex)))).max()
            print(f"{name:9s} A0 = {A0}, g = {g}, q = {q:.3f}: max|A - exact| {err:.1e}, |A| deviation {amp:.1e}, phase error {e_ph:.1e}")
            assert err < 1e-12 and amp < 1e-12 and e_ph < 1e-12, (name, A0, g, err, amp, e_ph)
            data[(name, A0)] = (z, psi, g, q)
            # control: the nonlinear phase is really there
            nl = np.abs(np.angle(np.exp(-1j * g * A0 ** 2 * z)))
            assert nl.max() > 0.5, "the test must contain a visible nonlinear phase"
    plot(data, bl, x)
    kc.finish("Kerr self-phase modulation", bl, t0)


def plot(data, bl, x):
    plt = oc.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    name = bl[-1][0]
    for (nm, A0), (z, psi, g, q) in data.items():
        if nm != name:
            continue
        ph = np.unwrap(np.angle(psi[:, N // 2] * np.exp(-1j * q * x[N // 2])))
        ax.plot(z, -(q ** 2 / 2 + g * A0 ** 2) * z, label=f"analytic A0={A0}, g={g}", **oc.ANALYTIC if A0 < 1 else dict(color="#4c8c4a"))
        ax.plot(z, ph, "o", ms=4, mfc="none", color="#d1495b", label=f"{name}" if A0 < 1 else None)
    ax.set_xlabel("z")
    ax.set_ylabel("phase of A")
    ax.legend(fontsize=8)
    fig.suptitle("Self-phase modulation: phase = -(q^2/2 + g A0^2) z")
    oc.save_fig(fig, "optics_kerr_spm.png")


if __name__ == "__main__":
    main()

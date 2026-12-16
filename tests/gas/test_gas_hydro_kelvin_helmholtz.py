"""Physics validation: linear growth rate of the Kelvin-Helmholtz instability of a 2D double shear layer.

Periodic unit box, rho = 1, P = 1 / gamma (sound speed 1), gamma = 1.4, u_x = U0 [tanh((y - 1/4) / a) - tanh((y - 3/4) / a) - 1],
U0 = 0.5 (Mach number M = U0 / c_s = 0.5), a = 0.04, seed v_y = DELTA sin(k x) exp(-(y - y_layer)^2 / (2 a^2)) at both layers,
k = 2 pi * 2 (ka = 0.503). The layers are 12.5 a apart, so the single-layer theory applies to each of them up to
exp(-k * 0.5) ~ 2e-3 corrections.
Theory (compressible Rayleigh equation of a tanh layer in a uniform gas; Lees & Lin 1946, Blumen 1970 J. Fluid Mech. 40, 769):
for a perturbation p'(y) exp(i k (x - c t)) on U(y) = U0 tanh(y / a) with uniform rho and P,
    p'' - 2 U' / (U - c) p' - k^2 (1 - (U - c)^2 / c_s^2) p = 0,   p -> exp(-kappa |y|), kappa^2 = k^2 (1 - (U_inf - c)^2 / c_s^2)
(derived here from the linearised Euler equations; it reproduces the exact neutral mode c = 0, p = i sech(y/a) at k a = 1, M = 0).
kh_growth_rate() solves it by integrating the Riccati equation for p'/p from +-Y to 0 and matching, c = i c_i (the mode is
stationary in the frame where the layer has zero mean velocity); sigma = k c_i. Checks: for M = 0 the maximum is 0.1897 U0 / a
at k a = 0.4446 (Michalke 1964 value for the tanh profile; asserted), and M = 0.5, k a = 0.503 gives sigma = 0.1336 U0 / a.
The numerical growth rate is the slope of ln A(t), A = amplitude of the k-mode of v_y (rms over y), for t >= T_FIT0
(after the initial adjustment of the seed to the eigenmode) while max|v_y| < 0.1 U0 (linear regime). Measured: N = 64 (2.5 cells per a)
no growth within t = 6, N = 128: sigma = 0.867 (-48 %), N = 256: sigma = 1.609 (-3.4 %) against the theoretical 1.666 (numerical
diffusion of the Rusanov flux damps thin layers), so only N = 256 is run (about 2 min).
Thresholds set after measuring (RTX 3070)."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from gas_hydro_common import *

GAMMA = 1.4
U0, A_WIDTH, MODE, DELTA = 0.5, 0.04, 2, 5e-3
MACH = U0                   # sound speed 1
T_FIT0 = 1.0                # start of the fit window: after the adjustment of the seed to the eigenmode
RESOLUTIONS = (256,)        # 128 is also possible (74 s) but gives -48 %: the layer is only 5 cells thick
TOL_FINEST = 0.04           # |sigma_num / sigma_theory - 1| at N = 256 (measured -1.2 %; -3.4 % with the old Rusanov scheme)


def kh_growth_rate(ka, mach, y_max=10.0):
    """sigma / (U0 / a) of the tanh shear layer from the compressible Rayleigh equation (see the module docstring)."""
    def mismatch(ci):
        c = 1j * ci

        def rhs(y, q):
            w = np.tanh(y) - c
            return -q * q + 2.0 / np.cosh(y) ** 2 / w * q + ka ** 2 * (1.0 - mach ** 2 * w * w)

        end = []
        for u_inf, y0 in ((1.0, y_max), (-1.0, -y_max)):
            kappa = np.sqrt(ka ** 2 * (1.0 - mach ** 2 * (u_inf - c) ** 2) + 0j)
            kappa = kappa if kappa.real > 0 else -kappa
            sol = solve_ivp(rhs, [y0, 0.0], [(-kappa if u_inf > 0 else kappa) + 0j], rtol=1e-10, atol=1e-12)
            end.append(sol.y[0, -1])
        return end[0] - end[1]

    ci = brentq(lambda x: mismatch(x).real, 0.05, 0.8, xtol=1e-12)
    return ka * ci


def run(n):
    x, y = cell_centres(2, n)
    k = 2 * np.pi * MODE
    ux = U0 * (np.tanh((y - 0.25) / A_WIDTH) - np.tanh((y - 0.75) / A_WIDTH) - 1.0)
    uy = DELTA * np.sin(k * x) * (np.exp(-(y - 0.25) ** 2 / (2 * A_WIDTH ** 2)) + np.exp(-(y - 0.75) ** 2 / (2 * A_WIDTH ** 2)))
    gas = make_gas(2, n, np.ones((n, n)), np.full((n, n), 1.0 / GAMMA), vel=[ux, uy], gamma=GAMMA)
    m0, p0, e0 = totals(gas)
    times, amps, vmax = [0.0], [], []

    def amplitude():
        vy = cp.asnumpy(gas.vy)
        coeff = np.fft.rfft(vy, axis=0)[MODE] * 2.0 / n               # k-mode at every y
        return float(np.sqrt(np.mean(np.abs(coeff) ** 2))), float(np.abs(vy).max())

    a, v = amplitude(); amps.append(a); vmax.append(v)

    def record(t):
        a, v = amplitude(); times.append(t); amps.append(a); vmax.append(v)

    t_end = 6.0
    t = 0.0
    while t < t_end and vmax[-1] < 0.1 * U0 * 1.2:
        t, _ = advance(gas, t + 0.05, t, callback=record)
    m1, p1, e1 = totals(gas)
    return np.array(times), np.array(amps), np.array(vmax), abs(m1 / m0 - 1), abs(e1 / e0 - 1), cp.asnumpy(gas.rho)


def fitted_rate(t, a, vmax):
    sel = (vmax < 0.1 * U0) & (t >= T_FIT0)
    slope, _ = np.polyfit(t[sel], np.log(a[sel]), 1)
    return slope, int(sel.sum())


def main():
    assert abs(kh_growth_rate(0.4446, 0.0) - 0.1897) < 1e-3, "Riccati solver does not reproduce the Michalke maximum"
    k = 2 * np.pi * MODE
    sigma_th = kh_growth_rate(k * A_WIDTH, MACH) * U0 / A_WIDTH
    sigma_inc = kh_growth_rate(k * A_WIDTH, 0.0) * U0 / A_WIDTH
    print(f"theory (single tanh layer, k a = {k * A_WIDTH:.3f}): sigma = {sigma_th:.4f} (M = {MACH}); incompressible {sigma_inc:.4f}")
    runs = {}
    rates = []
    for n in RESOLUTIONS:
        t0 = time.time()
        t, a, vmax, dm, de, rho = run(n)
        rate, npts = fitted_rate(t, a, vmax)
        rates.append(rate)
        runs[n] = (t, a)
        print(f"N={n}: sigma_num = {rate:.4f} ({rate / sigma_th - 1:+.1%} vs compressible theory), t_end = {t[-1]:.2f}, "
              f"{npts} fit points, max|v_y| = {vmax[-1]:.3f}, dm = {dm:.1e}, dE = {de:.1e}, {time.time() - t0:.0f} s")
        assert dm < 1e-12 and de < 1e-12, "mass or energy not conserved"

    err = [abs(r / sigma_th - 1) for r in rates]
    assert err[-1] < TOL_FINEST, f"growth rate error {err[-1]:.3f} at N={RESOLUTIONS[-1]}"

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for n in RESOLUTIONS:
        t, a = runs[n]
        ax[0].semilogy(t, a, label=f"N={n}")
    t = runs[RESOLUTIONS[-1]][0]
    a0 = runs[RESOLUTIONS[-1]][1][np.searchsorted(t, T_FIT0)]
    ax[0].semilogy(t, a0 * np.exp(sigma_th * (t - T_FIT0)), "k--", label=f"theory, sigma = {sigma_th:.3f}")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("amplitude of the k-mode of v_y"); ax[0].legend()
    ax[1].imshow(rho.T, origin="lower", extent=(0, 1, 0, 1)); ax[1].set_title(f"density, N={RESOLUTIONS[-1]}, last time")
    save_figure(fig, "hydro_kelvin_helmholtz.png")
    print("PASS: Kelvin-Helmholtz growth rate agrees with the linear theory")


if __name__ == "__main__":
    main()

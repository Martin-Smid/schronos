"""Physics validation: Sedov-Taylor blast wave in 2D (cylindrical) and 3D (spherical) against the self-similar solution.

A point explosion of energy E0 in a uniform cold gas (rho0 = 1, P0 = 1e-5, gamma = 5/3, periodic unit box, no gravity) has a strong
shock at R(t) = (E0 t^2 / (alpha rho0))^(1 / (nu + 2)), nu = dimension. The constant alpha is NOT copied: sedov_alpha() integrates
the similarity ODEs (Sedov 1959; Landau & Lifshitz, Fluid Mechanics, sec. 106, written for general nu): with u = Rdot xi V,
c^2 = Rdot^2 xi^2 Z, rho = rho0 G(xi), xi = r / R(t), the Euler equations give a 3x3 linear system for (xi G'/G, xi V', xi Z')
(solved in sedov_alpha), started from the strong-shock jump at xi = 1, and E0 = int (rho u^2 / 2 + P / (gamma - 1)) dV gives
alpha = S_nu (2 / (nu + 2))^2 int_0^1 G xi^(nu+1) (V^2 / 2 + Z / (gamma (gamma - 1))) dxi, S_nu = 2 pi^(nu/2) / Gamma(nu/2).
Check values: nu = 3, gamma = 1.4 gives 0.8511 (literature xi0 = 1.033 -> 0.851); nu = 3, gamma = 5/3 gives 0.4936;
nu = 2, gamma = 1.4 gives 0.984 (the 0.851 sometimes quoted is the gamma = 1.4 value, not gamma = 5/3).
The energy is put into the cells with r < 3 dx (uniform, normalised to exactly E0). The numerical shock radius is the outer
half-height crossing of the radially binned (angle averaged) density profile. Checked: R(t) vs the analytic law at four
times (R = 0.15 ... 0.30, i.e. >= 3 radii of the energy sphere), the fitted exponent of R(t), the shock radius along the axes vs
the diagonal (anisotropy of dimensional splitting), mass and energy conservation. Thresholds set after measuring (RTX 3070)."""

import time
from math import gamma as gamma_fn, pi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from gas_hydro_common import *

GAMMA = 5.0 / 3.0
E0, P0 = 1.0, 1e-5
R_TARGETS = (0.15, 0.20, 0.25, 0.30)
CASES = {2: (64, 128, 256), 3: (32, 64)}
MAX_ERR = {2: 0.03, 3: 0.07}            # max |R_num / R_exact - 1| over the four times at the finest N (measured 0.019 at N = 256, 0.062 at N = 64)
MAX_ANISO = {2: 0.01, 3: 0.02}          # |R_diagonal / R_axis - 1| of the OLD scheme (measured 0.005, 0.012)
# New default scheme (HLLC + SSP-RK2 + MC): measured |R_diag / R_axis - 1| at the finest N is 0.010 (2D, N = 256) and 0.063 (3D, N = 64),
# thresholds ~3x. A dimensionally split scheme makes the blast wave squarer (the shock is slower along the diagonal) and the less
# diffusive HLLC flux with RK2 + MC shows this grid imprint more than the diffusive Rusanov + Euler + minmod scheme does.
MAX_ANISO_NEW = {2: 0.03, 3: 0.18}
OLD_SCHEME = dict(riemann_solver="rusanov", sweep_order="fixed", time_integrator="euler", limiter="minmod")
MAX_EXPONENT_ERR = 0.04                 # |fitted exponent / (2 / (nu + 2)) - 1| (measured 0.010, 0.025)


def sedov_alpha(nu, gamma, xi_min=0.02):
    """Sedov constant alpha of R = (E t^2 / (alpha rho0))^(1 / (nu + 2)) from the similarity ODEs (see the module docstring)."""
    def rhs(s, y):  # s = ln xi, y = (ln G, V, Z)
        _, V, Z = y
        A = np.array([[V - 1, 1, 0], [2 * Z, 2 * gamma * (V - 1), 2], [-(gamma - 1) * (V - 1) * Z, 0, V - 1]])
        b = np.array([-nu * V, gamma * (nu + 2) * V - 2 * gamma * V * V - 4 * Z, Z * (nu + 2 - 2 * V)])
        return np.linalg.solve(A, b)

    y0 = [np.log((gamma + 1) / (gamma - 1)), 2 / (gamma + 1), 2 * gamma * (gamma - 1) / (gamma + 1) ** 2]
    sol = solve_ivp(rhs, [0.0, np.log(xi_min)], y0, rtol=1e-11, atol=1e-13, dense_output=True)
    s = np.linspace(0.0, np.log(xi_min), 20001)
    lnG, V, Z = sol.sol(s)
    f = np.exp(lnG) * np.exp((nu + 2) * s) * (0.5 * V ** 2 + Z / (gamma * (gamma - 1)))   # integrand per d ln xi
    trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 (cluster venvs) only has trapz
    integral = -trapezoid(f, s)
    return 2 * pi ** (nu / 2) / gamma_fn(nu / 2) * (2 / (nu + 2)) ** 2 * integral


def shock_radius(rho, radius, mask, dx):
    """Outer half-height crossing of the density profile binned in r (bin width dx) over the cells selected by mask."""
    bins = np.minimum((radius[mask] / dx).astype(int), int(0.5 / dx) - 1)
    nb = bins.max() + 1
    prof = np.bincount(bins, weights=rho[mask], minlength=nb) / np.maximum(np.bincount(bins, minlength=nb), 1)
    centre = (np.arange(nb) + 0.5) * dx
    peak = int(np.argmax(prof))
    half = 1.0 + 0.5 * (prof[peak] - 1.0)
    for i in range(peak, nb - 1):
        if prof[i + 1] < half <= prof[i]:
            return centre[i] + dx * (prof[i] - half) / (prof[i] - prof[i + 1]), prof[peak]
    return float("nan"), prof[peak]


def run(dim, n, alpha, **numerics):
    xs = cell_centres(dim, n)
    dx = 1.0 / n
    radius = np.sqrt(sum((x - 0.5) ** 2 for x in xs))
    inside = radius < 3 * dx
    pressure0 = np.full((n,) * dim, P0)
    pressure0[inside] += (GAMMA - 1.0) * E0 / (inside.sum() * dx ** dim)
    gas = make_gas(dim, n, np.ones((n,) * dim), pressure0, gamma=GAMMA, **numerics)
    m0, _, e0 = totals(gas)
    # angular sectors: close to a coordinate axis / close to the main diagonal (unit vector of all ones)
    unit = [(x - 0.5) / np.maximum(radius, 1e-30) for x in xs]
    cos_axis = np.max(np.abs(np.array(unit)), axis=0)
    cos_diag = np.abs(sum(unit)) / np.sqrt(dim)
    axis_mask, diag_mask = cos_axis > 0.97, cos_diag > 0.97
    rows, t, steps, steps_total = [], 0.0, 0, 0
    for target in R_TARGETS:
        t_target = np.sqrt(alpha * E0 ** -1 * target ** (dim + 2))
        t, k = advance(gas, t_target, t)
        steps_total += k
        rho = cp.asnumpy(gas.rho)
        r_all, peak = shock_radius(rho, radius, np.ones_like(rho, dtype=bool), dx)
        r_axis, _ = shock_radius(rho, radius, axis_mask, dx)
        r_diag, _ = shock_radius(rho, radius, diag_mask, dx)
        rows.append((t, r_all, r_axis, r_diag, peak))
    m1, _, e1 = totals(gas)
    return np.array(rows), abs(m1 / m0 - 1.0), abs(e1 / e0 - 1.0), steps_total, cp.asnumpy(gas.rho), radius


def main():
    alphas = {nu: sedov_alpha(nu, GAMMA) for nu in (2, 3)}
    print(f"alpha (gamma = 5/3): nu=2: {alphas[2]:.4f}, nu=3: {alphas[3]:.4f}; gamma = 1.4: nu=2: {sedov_alpha(2, 1.4):.4f}, "
          f"nu=3: {sedov_alpha(3, 1.4):.4f} (literature 0.851)")
    assert abs(sedov_alpha(3, 1.4) - 0.851) < 2e-3, "similarity integral does not reproduce the literature value 0.851"
    assert abs(alphas[3] - 0.4936) < 1e-3
    for label, numerics, max_aniso in (("old scheme", OLD_SCHEME, MAX_ANISO), ("default scheme", {}, MAX_ANISO_NEW)):
        out = {}
        for dim, ns in CASES.items():
            alpha = alphas[dim]
            for n in ns:
                t0 = time.time()
                rows, dm, de, steps, rho, radius = run(dim, n, alpha, **numerics)
                t_arr, r_all, r_axis, r_diag, peak = rows.T
                exact = (E0 * t_arr ** 2 / alpha) ** (1.0 / (dim + 2))
                err = r_all / exact - 1.0
                aniso = r_diag / r_axis - 1.0
                exponent = np.polyfit(np.log(t_arr), np.log(r_all), 1)[0]
                out[(dim, n)] = (rows, exact, rho, radius, err, aniso)
                print(f"[{label}] {dim}D N={n}: R/R_exact - 1 = " + ", ".join(f"{e:+.3f}" for e in err)
                      + f"; R_diag/R_axis - 1 = " + ", ".join(f"{a:+.3f}" for a in aniso)
                      + f"; exponent {exponent:.4f} (exact {2 / (dim + 2):.4f}); peak density {peak[-1]:.2f} (strong shock "
                      f"{(GAMMA + 1) / (GAMMA - 1):.1f}); dm = {dm:.1e}, dE = {de:.1e}; {steps} steps, {time.time() - t0:.0f} s")
                assert dm < 1e-12 and de < 1e-12, "mass or energy not conserved"
            rows, exact, rho, radius, err, aniso = out[(dim, ns[-1])]
            exponent = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 1]), 1)[0]
            assert np.abs(err).max() < MAX_ERR[dim], f"{dim}D: shock radius error {np.abs(err).max():.3f} above {MAX_ERR[dim]}"
            assert np.abs(aniso).max() < max_aniso[dim], f"{dim}D: diagonal/axis shock radius differs by {np.abs(aniso).max():.3f}"
            assert abs(exponent / (2 / (dim + 2)) - 1) < MAX_EXPONENT_ERR, f"{dim}D: exponent {exponent:.4f}"
            errs = [np.abs(out[(dim, n)][4]).max() for n in ns]
            assert errs[-1] < errs[0], f"{dim}D: shock radius error does not fall with N ({errs})"

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for dim, ns in CASES.items():
        for n in ns:
            rows, exact, *_ = out[(dim, n)]
            ax[0].plot(rows[:, 0], rows[:, 1] / exact, "o-", label=f"{dim}D N={n}")
    ax[0].axhline(1, color="k", lw=0.6); ax[0].set_xlabel("t"); ax[0].set_ylabel("R_num / R_Sedov"); ax[0].legend(fontsize=7)
    for dim, color in ((2, "C0"), (3, "C1")):
        n = CASES[dim][-1]
        rows, exact, rho, radius, *_ = out[(dim, n)]
        ax[1].plot(radius.ravel(), rho.ravel(), ".", ms=1, color=color, label=f"{dim}D N={n}, last time")
        ax[1].axvline(exact[-1], color=color, lw=0.6)
    ax[1].set_xlabel("r"); ax[1].set_ylabel("density"); ax[1].legend()
    rho2 = out[(2, CASES[2][-1])][2]
    ax[2].imshow(rho2.T, origin="lower", extent=(0, 1, 0, 1)); ax[2].set_title("2D density, last time")
    save_figure(fig, "hydro_sedov.png")
    print("PASS: Sedov-Taylor blast wave in 2D and 3D follows the self-similar solution")


if __name__ == "__main__":
    main()

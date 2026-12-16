"""Physics validation: the Sod shock tube in 2D along x, along y and along the diagonal of the periodic box (dimensional splitting).

Same Riemann problem as test_gas_sod_shock_tube.py (gamma = 1.4, high state rho = 1, P = 1 on a band of width 1/2, low state
rho = 0.125, P = 0.1, t = 0.1 of a unit box) and the same exact solution (Toro). In 2D the band is a function of x (or y) only,
or of x + y (diagonal: the 1D coordinate is q = (x + y)/sqrt(2), the period along q is L = 1/sqrt(2), so t = 0.1 L is the same
problem rescaled; cells on the jump of the band get the exact cell average). Checks:
  - 2D along x == 2D along y == 1D bit for bit (transposition error 0, transverse variation 0): an axis-aligned problem
    must not feel the other sweep at all;
  - diagonal: L1(rho) against the exact solution,
    mass and energy conserved to rounding, error converges with N, and the L1 error is not more than a factor
    DIAG_FACTOR above the axis-aligned one at the same N (the splitting + Rusanov anisotropy);
  - the diagonal solution stays a function of x + y only (rho constant along the anti-diagonals to rounding, hence rho == rho^T),
    but the velocity direction is NOT exactly diagonal: the sweeps are always done in the order x, y (Lie splitting), so
    vx != vy; the size of max|vx - vy| / max|v| is measured and bounded (0.039 at N = 128, 0.048 at N = 256: it does not fall with N).
Thresholds were set after measuring (RTX 3070, N = 128 and 256)."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gas_hydro_common import *
from test_gas_sod_shock_tube import exact_density, GAMMA, T_END, JUMP, LEFT, RIGHT

DIAG_FACTOR = 2.0       # diagonal L1 / axis-aligned L1 (measured 1.14, 1.26 with HLLC; 1.07-1.10 with Rusanov)
DIR_MAX = 0.02          # max |vx - vy| / max|v| of the diagonal run (measured 0.007 and 0.003 with alternating sweeps; 0.039 and 0.048 with the fixed order)


def band_axis(n, axis):
    x = cell_centres(2, n)[axis]
    high = (x >= 0.25) & (x < 0.75)
    return np.where(high, 1.0, 0.125), np.where(high, 1.0, 0.1)


def band_diagonal(n):
    """High band for k = i + j + 1 in [n/4, 3n/4) (x + y = k / n); cells whose centre lies exactly on a jump get the average."""
    i, j = np.indices((n, n))
    k = (i + j + 1) % n
    lo, hi = n // 4, 3 * n // 4
    w = np.where((k > lo) & (k < hi), 1.0, 0.0) + np.where((k == lo) | (k == hi), 0.5, 0.0)
    return RIGHT[0] + (LEFT[0] - RIGHT[0]) * w, RIGHT[2] + (LEFT[2] - RIGHT[2]) * w


def run(n, mode):
    rho0, p0 = band_diagonal(n) if mode == "diag" else band_axis(n, 0 if mode == "x" else 1)
    gas = make_gas(2, n, rho0, p0, gamma=GAMMA)
    m0, p_mom0, e0 = totals(gas)
    t_end = T_END * (2 ** -0.5 if mode == "diag" else 1.0)
    advance(gas, t_end)
    m1, p_mom1, e1 = totals(gas)
    if mode == "diag":
        return cp.asnumpy(gas.rho), t_end, abs(m1 / m0 - 1.0), abs(e1 / e0 - 1.0), np.abs(p_mom1 - p_mom0).max(), cp.asnumpy(gas.vx), cp.asnumpy(gas.vy)
    return cp.asnumpy(gas.rho), t_end, abs(m1 / m0 - 1.0), abs(e1 / e0 - 1.0), np.abs(p_mom1 - p_mom0).max()


def l1_axis(rho, axis, n):
    x = (np.arange(n) + 0.5) / n
    line = np.take(rho, 0, axis=1 - axis)
    m = x >= 0.5
    return float(np.mean(np.abs(line[m] - exact_density(x[m], T_END, JUMP))))


def l1_diagonal(rho, n, t_end):
    i, j = np.indices((n, n))
    s = ((i + j + 1) % n) / n                      # x + y modulo the period
    q = s / np.sqrt(2.0)                           # coordinate along the diagonal
    length = 1.0 / np.sqrt(2.0)
    right = s >= 0.5
    exact = exact_density(q[right], t_end, 0.75 * length)
    return float(np.mean(np.abs(rho[right] - exact)))


def main():
    rows, fig_data = [], {}
    for n in (128, 256):
        t0 = time.time()
        rx, _, mass_x, en_x, mom_x = run(n, "x")
        ry, _, mass_y, en_y, mom_y = run(n, "y")
        rd, t_d, mass_d, en_d, mom_d, vxd, vyd = run(n, "diag")
        seconds = time.time() - t0
        err_x, err_y, err_d = l1_axis(rx, 0, n), l1_axis(ry, 1, n), l1_diagonal(rd, n, t_d)
        transposition = float(np.abs(rx - ry.T).max())
        transverse = float(np.abs(rx - rx[:, :1]).max())
        k = (np.add.outer(np.arange(n), np.arange(n)) + 1) % n
        antidiag = max(float(np.abs(rd[k == kk] - rd[k == kk][0]).max()) for kk in range(n))   # rho should depend on x + y only
        direction = float(np.abs(vxd - vyd).max() / np.sqrt(vxd ** 2 + vyd ** 2).max())          # 0 for an exactly diagonal flow
        rows.append((n, err_x, err_y, err_d, transposition, transverse, antidiag, direction, max(mass_x, mass_y, mass_d),
                     max(en_x, en_y, en_d), seconds))
        fig_data[n] = (rx, rd, t_d)
        print(f"N={n}: L1 x = {err_x:.3e}, y = {err_y:.3e}, diagonal = {err_d:.3e} (ratio {err_d / err_x:.2f}); "
              f"|rho_x - rho_y^T| = {transposition:.1e}, transverse variation = {transverse:.1e}, "
              f"anti-diagonal variation of rho = {antidiag:.1e}, flow direction error max|vx-vy|/max|v| = {direction:.3f}; mass/energy change {rows[-1][8]:.1e}/{rows[-1][9]:.1e}; "
              f"max |dP| = {max(mom_x, mom_y, mom_d):.1e}; {seconds:.0f} s")

    # 1D reference at the same N: bitwise equality of the 2D axis-aligned run with the 1D run
    n = 128
    x = (np.arange(n) + 0.5) / n
    high = (x >= 0.25) & (x < 0.75)
    gas1 = make_gas(1, n, np.where(high, 1.0, 0.125), np.where(high, 1.0, 0.1), gamma=GAMMA)
    advance(gas1, T_END)
    diff_1d = float(np.abs(cp.asnumpy(gas1.rho) - fig_data[n][0][:, 0]).max())
    print(f"max |rho_1D - rho_2D(x)| = {diff_1d:.1e}")

    for n, err_x, err_y, err_d, transposition, transverse, antidiag, direction, mass, energy, _ in rows:
        assert transposition == 0.0 and transverse == 0.0, "axis-aligned 2D Sod is not the 1D solution"
        assert max(mass, energy) < 1e-12, "mass or energy not conserved"
        assert err_d < DIAG_FACTOR * err_x, f"diagonal Sod error {err_d:.3e} too far above the axis-aligned {err_x:.3e}"
        assert antidiag < 1e-12, f"diagonal solution is not a function of x + y only ({antidiag:.1e})"
        assert direction < DIR_MAX, f"flow direction error {direction:.3f} above {DIR_MAX}"
    assert diff_1d == 0.0, "2D along x is not bitwise the 1D run"
    assert rows[1][3] < 0.65 * rows[0][3], "diagonal Sod error does not converge with N"
    assert rows[1][1] < 0.6 * rows[0][1] and rows[0][1] < 1.1e-2 and rows[1][1] < 5.5e-3   # measured 7.9e-3, 3.8e-3 (old Rusanov 1.22e-2, 6.15e-3)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    n = 256
    rx, rd, t_d = fig_data[n]
    xs = (np.arange(n) + 0.5) / n
    ax[0].plot(xs, rx[:, 0], ".", ms=3, label="2D along x (N=256)")
    xe = np.linspace(0.5, 1, 400)
    ax[0].plot(xe, exact_density(xe, T_END, JUMP), "k-", lw=0.8, label="exact")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("density"); ax[0].legend()
    i, j = np.indices((n, n))
    s = ((i + j + 1) % n) / n
    ax[1].plot(s.ravel() / np.sqrt(2), rd.ravel(), ".", ms=1, label="2D diagonal (N=256), all cells")
    length = 1 / np.sqrt(2)
    qe = np.linspace(0.5 * length, length, 400)
    ax[1].plot(qe, exact_density(qe, t_d, 0.75 * length), "k-", lw=0.8, label="exact")
    ax[1].set_xlabel("q = (x + y)/sqrt(2)"); ax[1].legend()
    save_figure(fig, "hydro_sod_multidim.png")
    print("PASS: 2D Sod along x, y and the diagonal agrees with the exact Riemann solution")


if __name__ == "__main__":
    main()

"""Physics validation: advection of a smooth density wave with constant velocity (a contact wave), 1D, 2D and 3D.

Periodic unit box, gamma = 1.4, P = 1, v = (1, ..., 1) constant, rho = 1 + 0.5 prod_i sin(2 pi x_i) (1D: 1 + 0.5 sin(2 pi x)).
After t = T_END = 0.5 the profile has moved by half a box length per axis; the exact solution is rho(x - t).
Measured: L1(rho) error, the observed convergence order (least-squares slope over all resolutions; local orders 1.2 to 1.5: minmod
clips the extrema and there is one Euler stage per sweep, so the order is between 1 and 2), the departure of v and P from their uniform values, and the relative change of
total mass, momentum and energy (flux form: rounding only).
Thresholds (written below as constants) were set after measuring on the RTX 3070."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gas_hydro_common import *

GAMMA = 1.4
CASES = {1: (32, 64, 128, 256), 2: (32, 64, 128), 3: (16, 32, 64)}
T_END = 0.5
MIN_ORDER = 1.6         # least-squares convergence order over all resolutions must exceed this (measured 1.94, 1.85, 1.86 with SSP-RK2 + MC; 1.30, 1.28, 1.36 with the old Euler + minmod)
MAX_ERR_FINEST = {1: 3.3e-4, 2: 1.2e-3, 3: 3.6e-3}   # L1(rho) at the finest N; measured 1.1e-4, 4.1e-4, 1.2e-3 (old scheme 2.2e-3, 4.8e-3, 9.4e-3)
CONSERVATION = 1e-12    # relative change of mass, momentum (per component, relative to rho v), energy


def run(dim, n):
    xs = cell_centres(dim, n)
    wave = np.ones((n,) * dim)
    for x in xs:
        wave = wave * np.sin(2 * np.pi * x)
    rho0 = 1.0 + 0.5 * wave
    wave_t = np.ones((n,) * dim)
    for x in xs:
        wave_t = wave_t * np.sin(2 * np.pi * (x - T_END))
    exact = 1.0 + 0.5 * wave_t
    gas = make_gas(dim, n, rho0, np.ones_like(rho0), vel=[np.ones_like(rho0) for _ in range(dim)], gamma=GAMMA)
    m0, p0, e0 = totals(gas)
    t, steps = advance(gas, T_END)
    m1, p1, e1 = totals(gas)
    err = float(np.mean(np.abs(cp.asnumpy(gas.rho) - exact)))
    dv = max(float(cp.max(cp.abs(v - 1.0))) for v in gas.vel)
    dp = float(np.abs(pressure(gas) - 1.0).max())
    cons = max(abs(m1 / m0 - 1.0), np.abs(p1 / p0 - 1.0).max(), abs(e1 / e0 - 1.0))
    return err, dv, dp, cons, steps, cp.asnumpy(gas.rho), exact


def main():
    results = {}
    for dim, ns in CASES.items():
        errs = []
        for n in ns:
            t0 = time.time()
            err, dv, dp, cons, steps, rho, rho0 = run(dim, n)
            errs.append(err)
            results[(dim, n)] = (err, rho, rho0)
            order = np.log2(errs[-2] / errs[-1]) if len(errs) > 1 else float("nan")
            print(f"{dim}D N={n}: L1(rho) = {err:.3e}, order = {order:.2f}, max|v-1| = {dv:.1e}, max|P-1| = {dp:.1e}, "
                  f"conservation = {cons:.1e}, {steps} steps, {time.time() - t0:.1f} s")
            assert cons < CONSERVATION, f"{dim}D N={n}: mass/momentum/energy changed by {cons:.1e}"
            assert dv < 1e-2 and dp < 1e-2, f"{dim}D N={n}: velocity or pressure of the contact wave is not uniform"
        order = -np.polyfit(np.log2(ns), np.log2(errs), 1)[0]
        print(f"{dim}D: least-squares order over N = {ns}: {order:.2f}")
        assert order > MIN_ORDER, f"{dim}D: convergence order {order:.2f} below {MIN_ORDER}"
        assert all(a > b for a, b in zip(errs, errs[1:])), f"{dim}D: error does not fall monotonically with N"
        assert errs[-1] < MAX_ERR_FINEST[dim], f"{dim}D: L1 error {errs[-1]:.3e} above {MAX_ERR_FINEST[dim]:.1e}"

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for dim, ns in CASES.items():
        ax[0].loglog(ns, [results[(dim, n)][0] for n in ns], "o-", label=f"{dim}D")
    ref = np.array([16, 256.0])
    ax[0].loglog(ref, 0.03 * (16 / ref), "k:", label="order 1")
    ax[0].loglog(ref, 0.03 * (16 / ref) ** 2, "k--", label="order 2")
    ax[0].set_xlabel("N"); ax[0].set_ylabel("L1(rho)"); ax[0].legend()
    for n in CASES[1]:
        _, rho, rho0 = results[(1, n)]
        ax[1].plot((np.arange(n) + 0.5) / n, rho, label=f"N={n}")
    ax[1].plot((np.arange(256) + 0.5) / 256, results[(1, 256)][2], "k-", lw=0.6, label="exact")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("rho at t = 0.5"); ax[1].legend()
    save_figure(fig, "hydro_advection.png")
    print("PASS: advected density wave converges and conserves mass, momentum and energy in 1D, 2D and 3D")
    return True


if __name__ == "__main__":
    main()

"""Norm, energy, U(1) invariance and time-order convergence of the diagonal models (kerr, cubic_quintic), 1D, hbt = m = 1.

(e) N = 64, L = 10, h = 0.02, 150 steps, smooth state with 3 modes: norm to 1e-13 (threshold 1e-11); logged energy K + W + U_self
    max |dE/E| 7e-6 (kerr) and 1.2e-5 (cubic_quintic) (second order in h; thresholds 1e-4); global phase: psi(t; e^{ia} psi0) = e^{ia} psi(t; psi0)
    to 1e-13 (threshold 1e-11); the logged W changes by exactly U_self relative to g = 0 (energy ledger contains the term);
    cubic_quintic homogeneous state: phase exp(-i (g A^2 + g5 A^4) t) to 1e-10, and g5 = 0 gives the kerr result bit for bit.
(h) order 4 and 6 with the term on (kerr g = -1.5, N = 32, T = 1, error against order 6 with 200 steps): the slope between steps 8 and 16
    stays in [3.8, 4.2] (measured 3.95) for order 4 and in [5.5, 6.3] (measured 5.83; 5.92 between 12 and 24) for order 6; order 2 gives 1.99.
"""
from selfint_helpers import *      # noqa: F401,F403


def smooth_state(x, L):
    return (0.8 + 0.2 * np.cos(2 * np.pi * x / L) + 0.1 * np.sin(4 * np.pi * x / L)) * np.exp(0.5j * np.sin(2 * np.pi * x / L)) + 0j


def conservation():
    N, L, h, steps = 64, 10.0, 0.02, 150
    x = grid(N, L)
    psi0 = smooth_state(x, L)
    for kw in (dict(self_int_model="kerr", self_int_g=1.2), dict(self_int_model="cubic_quintic", self_int_g=-0.8, self_int_g5=0.9)):
        (psi,), energy = run(*make_sim([psi0], L, h, steps, **kw), diagnostics_every=10)
        dN = abs(np.sum(np.abs(psi) ** 2) / np.sum(np.abs(psi0) ** 2) - 1)
        dE = (energy["E_total"] / energy["E_total"][0] - 1).abs().max()
        (psi_u1,), _ = run(*make_sim([np.exp(0.7j) * psi0], L, h, steps, **kw), diagnostics_every=50)
        u1 = np.abs(psi_u1 - np.exp(0.7j) * psi).max()
        free = dict(kw, self_int_g=0.0, self_int_g5=0.0)
        _, energy_free = run(*make_sim([psi0], L, h, 1, **free), diagnostics_every=1)
        u_self = energy["W"][0] - energy_free["W"][0]
        rho = np.abs(psi0) ** 2
        g5 = kw.get("self_int_g5", 0.0)
        expected = np.sum(0.5 * kw["self_int_g"] * rho ** 2 + g5 / 3 * rho ** 3) * L / N
        assert dN < 1e-11 and dE < 1e-4 and u1 < 1e-11 and abs(u_self / expected - 1) < 1e-12, (kw, dN, dE, u1, u_self, expected)
        print(f"  (e) {kw['self_int_model']}: dN {dN:.1e}, max|dE/E| {dE:.1e}, U(1) {u1:.1e}, U_self ledger {u_self:.4f}")


def cubic_quintic_exact():
    N, L, A, g, g5, T = 16, 10.0, 0.9, -0.8, 0.9, 1.5
    (psi,), _ = run(*make_sim([np.full(N, A) + 0j], L, 0.01, 150, self_int_model=3, self_int_g=g, self_int_g5=g5), diagnostics_every=50)
    err = np.abs(psi - A * np.exp(-1j * (g * A ** 2 + g5 * A ** 4) * T)).max()
    x = grid(64, 10.0)
    psi0 = smooth_state(x, 10.0)
    (a,), _ = run(*make_sim([psi0], 10.0, 0.02, 50, self_int_model=3, self_int_g=1.2, self_int_g5=0.0), diagnostics_every=50)
    (b,), _ = run(*make_sim([psi0], 10.0, 0.02, 50, self_int_model=1, self_int_g=1.2), diagnostics_every=50)
    assert err < 1e-10 and np.array_equal(a, b), (err, np.abs(a - b).max())
    print(f"  cubic_quintic homogeneous phase error {err:.1e}; g5 = 0 equals kerr bitwise")


def convergence():
    N, L, T = 32, 6 * np.pi, 1.0
    x = grid(N, L)
    psi0 = (1 + 0.5 * np.cos(x / 3) + 0.3j * np.sin(2 * x / 3)) + 0j
    final = lambda order, steps: run(*make_sim([psi0], L, T / steps, steps, order=order, self_int_model="kerr", self_int_g=-1.5),
                                     diagnostics_every=10 ** 6)[0][0]
    ref = final(6, 200)
    for order, steps_list, low, high in ((2, (20, 40), 1.9, 2.1), (4, (8, 16), 3.8, 4.2), (6, (8, 16), 5.5, 6.3)):
        err = [np.linalg.norm(final(order, st) - ref) / np.linalg.norm(ref) for st in steps_list]
        slope = np.log(err[0] / err[1]) / np.log(2)
        assert low < slope < high, (order, err, slope)
        print(f"  (h) order {order}: errors {err[0]:.2e} {err[1]:.2e}, slope {slope:.2f}")


def main():
    conservation()
    cubic_quintic_exact()
    convergence()
    print("PASS: self-interaction: norm, energy ledger, U(1), cubic-quintic exact phase, convergence orders 2/4/6")


if __name__ == "__main__":
    main()

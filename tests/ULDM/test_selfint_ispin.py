"""Model 2 ('ispin', arXiv:2211.08433 eq. 2.4): i hbt dpsi_i/dt = -kappa [ (psi.psi) psi_i^* + 2 (psi^*.psi) psi_i ], all wave functions = the
components of one vector psi, psi.psi = sum_j psi_j^2 without conjugation. hbt = m = c = 1: kappa = lambda / 4.

(1) the exact vector kick (apply_ispin_kick) equals an independent ODE integration (scipy DOP853, rtol 1e-13) at random points with 3
    components, for a generic state (omega != 0), for real parallel components (|s| = rho, omega = 0) and one component; measured max
    difference 4e-12, threshold 1e-10; rho = psi^*.psi and |psi.psi| are conserved to 1e-13 (threshold 1e-12);
(2) one component: the ispin evolution equals kerr with g = -3 kappa (full sim.evolve, N = 64): measured difference 1e-14, threshold 1e-11;
(3) three components (spin-1 Wave_vector_class), 150 steps: norm to 1e-13 (threshold 1e-11), logged energy K + W + U_self max |dE/E| measured ~3e-5 (second order
    in h; threshold 1e-4; lambda = -2, repulsive: an attractive lambda collapses in this box), global U(1) phase: psi(t; e^{i a} psi0) = e^{i a} psi(t; psi0) to 1e-12, SO(3) rotation of the components
    commutes with the evolution to 1e-12 (the model is SO(3) invariant, as the paper states); lambda = 0 gives the free evolution.
"""
from scipy.integrate import solve_ivp

from selfint_helpers import *      # noqa: F401,F403
from schronos.Classes.Propagator_Class import Propagator_Class
import shutil
from types import SimpleNamespace


def reference_kick(psi0, lam, dt):
    """i dpsi_i/dt = -lam [ (psi.psi) psi_i^* + 2 (psi^*.psi) psi_i ] at one point, scipy."""
    def rhs(_, y):
        psi = y[:len(y) // 2] + 1j * y[len(y) // 2:]
        d = 1j * lam * (np.sum(psi * psi) * np.conj(psi) + 2 * np.sum(np.abs(psi) ** 2) * psi)
        return np.concatenate([d.real, d.imag])
    y0 = np.concatenate([psi0.real, psi0.imag])
    y = solve_ivp(rhs, (0, dt), y0, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    return y[:len(y) // 2] + 1j * y[len(y) // 2:]


def exact_kick():
    rng = np.random.default_rng(1)
    n_comp, n_pts, lam_value, dt = 3, 6, 4.0, 0.37                    # kappa = lambda / 4 = 1
    generic = rng.normal(size=(n_comp, n_pts)) + 1j * rng.normal(size=(n_comp, n_pts))
    parallel = np.exp(1j * rng.normal(size=n_pts)) * rng.normal(size=(n_comp, n_pts))   # psi_j = real_j * common phase: |s| = rho
    sim, root = make_sim([np.zeros(n_pts)] * 3, 10.0, 0.01, 1, self_int_model=2, self_int_lambda=lam_value)
    prop = sim.evolution.propagator
    shutil.rmtree(root, ignore_errors=True)
    for name, state in (("generic", generic), ("parallel", parallel), ("one component", generic[:1])):
        wave_functions = [SimpleNamespace(psi=cp.asarray(row)) for row in state]
        prop.apply_ispin_kick(wave_functions, dt)
        new = np.array([cp.asnumpy(wf.psi) for wf in wave_functions])
        ref = np.array([reference_kick(state[:, i], 1.0, dt) for i in range(n_pts)]).T
        diff = np.abs(new - ref).max()
        d_rho = np.abs(np.sum(np.abs(new) ** 2, 0) - np.sum(np.abs(state) ** 2, 0)).max()
        d_s = np.abs(np.abs(np.sum(new ** 2, 0)) - np.abs(np.sum(state ** 2, 0))).max()
        assert diff < 1e-10 and d_rho < 1e-12 and d_s < 1e-12, (name, diff, d_rho, d_s)
        print(f"  (1) {name}: kick vs ODE {diff:.1e}, d rho {d_rho:.1e}, d |s| {d_s:.1e}")


def scalar_reduction():
    N, L, h, steps, lam = 64, 10.0, 0.02, 150, -2.0
    x = grid(N, L)
    psi0 = (1 + 0.5 * np.cos(2 * np.pi * x / L)) * np.exp(2j * np.pi * x / L) + 0j
    (a,), _ = run(*make_sim([psi0], L, h, steps, self_int_model="ispin", self_int_lambda=lam), diagnostics_every=50)
    (b,), _ = run(*make_sim([psi0], L, h, steps, self_int_model="kerr", self_int_g=-3 * lam / 4), diagnostics_every=50)
    diff = np.abs(a - b).max()
    assert diff < 1e-11, diff
    print(f"  (2) scalar ispin vs kerr(g = -3 kappa): {diff:.1e}")


def multicomponent():
    N, L, h, steps, lam = 64, 10.0, 0.02, 150, -2.0
    x = grid(N, L)
    rng = np.random.default_rng(3)
    comps = [(0.6 + 0.3 * np.cos(2 * np.pi * (j + 1) * x / L + rng.normal())) * np.exp(1j * (2 * np.pi * j * x / L + rng.normal())) for j in range(3)]

    def evolve(state, **kw):
        return run(*make_sim(state, L, h, steps, self_int_model=2, **kw), diagnostics_every=10)

    psi, energy = evolve(comps, self_int_lambda=lam)
    norm = abs(sum(np.sum(np.abs(p) ** 2) for p in psi) / sum(np.sum(np.abs(p) ** 2) for p in comps) - 1)
    dE = (energy["E_total"] / energy["E_total"][0] - 1).abs().max()
    assert norm < 1e-11 and dE < 1e-4, (norm, dE)
    alpha = 0.9
    psi_u1, _ = evolve([np.exp(1j * alpha) * c for c in comps], self_int_lambda=lam)
    u1 = max(np.abs(a - np.exp(1j * alpha) * b).max() for a, b in zip(psi_u1, psi))
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))              # orthogonal matrix (SO(3) up to a reflection: the model is O(3) invariant)
    rotated = [sum(R[i, j] * comps[j] for j in range(3)) for i in range(3)]
    psi_rot, _ = evolve(rotated, self_int_lambda=lam)
    rot = max(np.abs(psi_rot[i] - sum(R[i, j] * psi[j] for j in range(3))).max() for i in range(3))
    assert u1 < 1e-12 and rot < 1e-12, (u1, rot)
    free, _ = evolve(comps, self_int_lambda=0.0)
    free_ref, _ = run(*make_sim(comps, L, h, steps), diagnostics_every=50)
    assert max(np.abs(a - b).max() for a, b in zip(free, free_ref)) < 1e-14
    print(f"  (3) three components: dN {norm:.1e}, max|dE/E| {dE:.1e}, U(1) {u1:.1e}, rotation {rot:.1e}")


def main():
    exact_kick()
    scalar_reduction()
    multicomponent()
    print("PASS: ispin model: exact vector kick, scalar reduction, norm, energy, U(1) and rotation invariance")


if __name__ == "__main__":
    main()

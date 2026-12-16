"""Common code of the Kerr (nonlinear optics) tests 9-11.

Mapping (see optics_common.py): Kerr medium dn = n2 I  ->  V = g |A|^2 with g = -k n2 / n0 (k = 1: g = -n2 / n0 ... in the rescaled lengths),
g < 0 self-focusing. The solver adds this term as self_int_model='kerr', self_int_g=g (docs/self_interaction.md: V psi = g |psi|^2 psi, hbar = m = 1 without units,
psi is the amplitude itself, so the convention is exactly i dpsi/dz = -(1/2) Laplacian psi + g |psi|^2 psi).

Two propagators with the same signature propagate(psi0, dim, N, L, g, h, steps_per_snap, n_snap) -> (z, psi snapshots):
  * propagate_reference: an INDEPENDENT minimal Strang split-step NLSE written here with numpy (not part of the solver): half Kerr phase
    exp(-i g |psi|^2 h/2), free drift in k space exp(-i k^2 h/2), half Kerr phase. Used to prove the logic of the tests (and as the control of the analytic results);
  * propagate_solver: the solver (order 4, no gravity, hbar = m = 1) with the Kerr term.
solver_has_kerr() tells whether Simulation_Class knows self_int_model; if not the tests print PENDING and only the reference part runs.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc
from scipy.integrate import solve_ivp


def solver_has_kerr():
    src = (oc.ROOT / "schronos" / "Classes" / "Simulation_Class.py").read_text(encoding="utf8")
    return "self_int_model" in src


def propagate_reference(psi0, dim, N, L, g, h, steps_per_snap, n_snap):
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    ksq = sum(kk ** 2 for kk in np.meshgrid(*[k] * dim, indexing="ij")) if dim > 1 else k ** 2
    drift = np.exp(-0.5j * h * ksq)
    psi = np.array(psi0, dtype=complex)
    out = [psi.copy()]
    for _ in range(n_snap):
        for _ in range(steps_per_snap):
            psi = psi * np.exp(-0.5j * h * g * np.abs(psi) ** 2)
            psi = np.fft.ifftn(drift * np.fft.fftn(psi))
            psi = psi * np.exp(-0.5j * h * g * np.abs(psi) ** 2)
        out.append(psi.copy())
    return np.arange(n_snap + 1) * steps_per_snap * h, np.array(out)


def propagate_solver(psi0, dim, N, L, g, h, steps_per_snap, n_snap, order=4):
    z, psi = oc.run_solver(dim, N, L, lambda ax: psi0, h=h, steps_per_snap=steps_per_snap, n_snap=n_snap, order=order,
                           sim_kwargs=dict(self_int_model="kerr", self_int_g=g))
    return z, psi


def backends():
    """[(name, function)] to run: the reference always, the solver when it has the Kerr term (else a PENDING message)."""
    out = [("reference", propagate_reference)]
    if solver_has_kerr():
        out.append(("solver", propagate_solver))
    else:
        print("PENDING: Simulation_Class has no self_int_model (Kerr term): the solver part of this test is skipped, only the reference NLSE was run")
    return out


def finish(name, backend_list, t0):
    import time
    if len(backend_list) == 2:
        print(f"PASS: {name} ({time.time() - t0:.1f} s)")
    else:
        print(f"PENDING (reference only, no solver run): {name} ({time.time() - t0:.1f} s)")


# ---------------------------------------------------------------------------------------------------------------------
# diagnostics on a snapshot (all spectral, independent of the solver)
# ---------------------------------------------------------------------------------------------------------------------
def mass(psi, dx):
    return float(np.sum(np.abs(psi) ** 2) * dx ** psi.ndim)


def momentum(psi, N, L):
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    dpsi = np.fft.ifft(1j * k * np.fft.fft(psi))
    return float(np.imag(np.sum(np.conj(psi) * dpsi)) * (L / N))


def energy(psi, N, L, g):
    """1D Hamiltonian E = int (1/2)|psi_x|^2 + (g/2)|psi|^4 dx."""
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    dpsi = np.fft.ifft(1j * k * np.fft.fft(psi))
    dx = L / N
    return float(np.sum(0.5 * np.abs(dpsi) ** 2 + 0.5 * g * np.abs(psi) ** 4) * dx)


def townes():
    """Townes profile R(r) of R'' + R'/r - R + R^3 = 0 (R'(0) = 0, R -> 0) by shooting on R(0) (bisection) and its norm N_c = 2 pi int R^2 r dr.
    Returns (r, R, N_c, R0). Independent of the solver. Literature: R(0) = 2.2062, N_c = 11.70 (Chiao, Garmire, Townes 1964; Fibich 2015)."""
    def shoot(R0, rmax=14.0):
        def rhs(r, y):
            return [y[1], -y[1] / r + y[0] - y[0] ** 3]
        ev_neg = lambda r, y: y[0]
        ev_neg.terminal = True
        ev_up = lambda r, y: y[1]
        ev_up.terminal = True
        r0 = 1e-6
        sol = solve_ivp(rhs, (r0, rmax), [R0 + r0 ** 2 * (R0 - R0 ** 3) / 4, r0 * (R0 - R0 ** 3) / 2], events=[ev_neg, ev_up], rtol=1e-12, atol=1e-14, dense_output=True)
        # R0 too large: R crosses zero first (event 0); too small: R' turns positive first (event 1)
        return sol, (len(sol.t_events[0]) > 0)
    lo, hi = 2.0, 2.4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        sol, crossed = shoot(mid)
        if crossed:
            hi = mid
        else:
            lo = mid
    sol, _ = shoot(0.5 * (lo + hi))
    rcut = sol.t[-1]
    r = np.linspace(1e-6, min(rcut, 9.0), 20001)
    R = sol.sol(r)[0]
    Nc = 2 * np.pi * np.trapz(R ** 2 * r, r) if not hasattr(np, "trapezoid") else 2 * np.pi * np.trapezoid(R ** 2 * r, r)
    return r, R, Nc, 0.5 * (lo + hi)

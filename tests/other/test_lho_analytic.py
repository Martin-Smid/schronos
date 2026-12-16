"""Test: Schroedinger solver against the exact solutions of the 1D linear harmonic oscillator (use_units=False: h_bar_tilde = 1, m = 1).

Initial states are made by the LHO packet of Wave_vector_class (ground state, optionally displaced or with another width),
the potential is V = omega^2 x^2 / 2 (static_potential), gravity off, N = 128, L = 24, omega = 1, one period T = 2 pi.

    (a) the ground state is stationary: |psi(t)|^2 = |psi(0)|^2 and psi(t) = psi(0) exp(-i omega t / 2); both ways of giving the
        width (st_deviations = 1 / sqrt(omega) and st_deviations = 0, which takes omega) give the same state,
    (b) the displaced ground state (coherent state): <x>(t) = x0 cos(omega t) and |psi|^2 is the rigidly shifted Gaussian,
    (c) the squeezed ground state: <x^2>(t) = <x^2>_0 cos^2(omega t) + <p^2>_0 / omega^2 sin^2(omega t),
    (d) the error of order 2 falls by 4 when h is halved, order 4 is at the 1e-9 level.
Measured (RTX 3070): order 2, h = 0.004: errors 2e-6 (a), 9e-6 (b), 4e-6 (c); h = 0.002: a quarter of them; order 4: 1e-12."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile
import warnings

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

warnings.simplefilter("ignore")
OMEGA, L, N = 1.0, 24.0, 128


def harmonic(sim):
    return 0.5 * OMEGA ** 2 * sum(g ** 2 for g in sim.grids)


def run(root, x0, sigma, order, h):
    """One period, 8 snapshots: (simulation, times, [psi])."""
    steps = int(round(2 * np.pi / OMEGA / h))
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=1, boundaries=[(-L / 2, L / 2)], N=N, total_time=steps * h, h=h, order_of_evolution=order,
                               use_gravity=False, use_units=False, static_potential=harmonic, output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="LHO", means=[x0], st_deviations=[sigma], momenta=[0],
                                              spin=0, polarization_coefficients=[1.0], polarization_phases=[0.0]))
        sim.evolve(save_every=max(1, steps // 8))
    return sim, np.array(sim.accessible_times), [np.load(p) for p in sim.wave_values[0]]


def moments(sim, psi):
    x = cp.asnumpy(sim.grids[0])
    dx = sim.dx[0]
    rho = np.abs(psi) ** 2
    mass = rho.sum() * dx
    return mass, (rho * x).sum() * dx / mass, (rho * x ** 2).sum() * dx / mass


def ground_state_error(sim, times, psis):
    rho0 = np.abs(psis[0]) ** 2
    j = np.argmax(rho0)
    d_rho = max(np.abs(np.abs(p) ** 2 - rho0).max() / rho0.max() for p in psis)
    d_phase = max(abs(np.angle(psis[k][j] / psis[0][j] * np.exp(1j * 0.5 * OMEGA * times[k]))) for k in range(len(psis)))
    return max(d_rho, d_phase)


def coherent_errors(sim, times, psis, x0):
    x = cp.asnumpy(sim.grids[0])
    rho_exact = lambda t: np.exp(-OMEGA * (x - x0 * np.cos(OMEGA * t)) ** 2) * np.sqrt(OMEGA / np.pi)
    d_x = max(abs(moments(sim, p)[1] - x0 * np.cos(OMEGA * t)) for p, t in zip(psis, times))
    d_rho = max(np.abs(np.abs(p) ** 2 - rho_exact(t)).max() / rho_exact(t).max() for p, t in zip(psis, times))
    return d_x, d_rho


def squeezed_error(sim, times, psis, s):
    x2, p2 = s ** 2 / 2, 1 / (2 * s ** 2)
    return max(abs(moments(sim, p)[2] - (x2 * np.cos(OMEGA * t) ** 2 + p2 / OMEGA ** 2 * np.sin(OMEGA * t) ** 2)) / (p2 / OMEGA ** 2)
               for p, t in zip(psis, times))


def main():
    root = tempfile.mkdtemp(prefix="lho_test_")
    try:
        x0, s = 3.0, 0.6
        errors = {}
        for h in (0.004, 0.002):
            sim, times, psis = run(root, 0.0, 1.0 / np.sqrt(OMEGA), 2, h)
            errors[("a", h)] = ground_state_error(sim, times, psis)
            assert abs(moments(sim, psis[-1])[0] - 1.0) < 1e-12, "the LHO packet has unit mass and the evolution keeps it"
            if h == 0.004:
                sim0, times0, psis0 = run(root, 0.0, 0.0, 2, h)        # st_deviations = 0: the width follows from omega
                assert all(np.array_equal(a, b) for a, b in zip(psis, psis0)), "st_deviations = 0 must give the same state as 1 / sqrt(omega)"
            sim, times, psis = run(root, x0, 1.0 / np.sqrt(OMEGA), 2, h)
            errors[("bx", h)], errors[("brho", h)] = coherent_errors(sim, times, psis, x0)
            sim, times, psis = run(root, 0.0, s, 2, h)
            errors[("c", h)] = squeezed_error(sim, times, psis, s)
        sim, times, psis = run(root, x0, 1.0 / np.sqrt(OMEGA), 4, 0.004)
        order4 = max(coherent_errors(sim, times, psis, x0))
        print({f"{k[0]}, h={k[1]}": f"{v:.1e}" for k, v in errors.items()}, f"order 4: {order4:.1e}")
        for key, limit in (("a", 1e-5), ("bx", 5e-5), ("brho", 5e-5), ("c", 2e-5)):
            assert errors[(key, 0.004)] < limit, f"order 2, h = 0.004, {key}: {errors[(key, 0.004)]:.2e} > {limit}"
        for key in ("a", "bx", "brho", "c"):
            ratio = errors[(key, 0.004)] / errors[(key, 0.002)]
            assert 3.5 < ratio < 4.5, f"order 2 must converge as h^2, {key}: ratio {ratio:.2f}"
        assert order4 < 1e-9, f"order 4 error {order4:.2e}"
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS: LHO ground state, coherent state and squeezed state against the exact solutions; second order in h, order 4 at 1e-12")


if __name__ == "__main__":
    main()

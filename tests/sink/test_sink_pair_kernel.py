"""Test: softened sink-sink force (SinkNBody._pair_accelerations, softened_force_kernel) and its energy.

 1 the kernel g(r; s) = [erf(x/sqrt2) - sqrt(2/pi) x exp(-x^2/2)] / r^2 is accurate at small x (the closed form loses digits
   as 1 / x^3; below x = 0.5 a Taylor series is used) and continuous at the switch
 2 coincident sinks: zero force, finite energy;  3 very small separations
 4 Newton's third law for extended receivers (smooth_force), unequal masses, reservoir fractions and widths, periodic wrap;
   with smooth_force = False it holds only for equal source profiles (the asymmetry is measured)
 5 the pair acceleration is minus the derivative of the pair potential energy (finite differences)"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, softened_force_kernel
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 8.0


def make_sim(N=16):
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def make_sinks(sim, masses, reservoirs, positions, smooth, eps_bh=0.4, eps_cusp=0.9, velocities=None):
    sink = SinkNBody(simulation=sim, N_sinks=len(masses), initial_masses=masses, initial_positions=positions,
                     initial_velocities=velocities or [[0.0] * 3] * len(masses), softening_bh=eps_bh, softening_cusp=eps_cusp,
                     smooth_force=smooth)
    sink.mass_res = cp.asarray(reservoirs, dtype=cp.float64)
    sink.masses = sink.mass_bh + sink.mass_res
    return sink


def reference_kernel(x):
    import mpmath as mp
    mp.mp.dps = 60
    x = mp.mpf(x)
    return float((mp.erf(x / mp.sqrt(2)) - mp.sqrt(2 / mp.pi) * x * mp.e ** (-x ** 2 / 2)) / x ** 2)


def check_kernel():
    try:
        import mpmath  # noqa: F401
    except ImportError:
        print("1 mpmath is not installed: kernel accuracy check skipped")
        return
    worst = 0.0
    for x in (1.0e-9, 1.0e-6, 1.0e-3, 0.01, 0.1, 0.3, 0.49999, 0.5, 0.50001, 0.7, 1.0, 2.0, 5.0):
        value = float(softened_force_kernel(cp.asarray([x]), 1.0)[0])
        error = abs(value / reference_kernel(x) - 1.0)
        worst = max(worst, error)
        assert error < 1.0e-14, f"x = {x}: relative error {error:.1e}"
    # the closed form that was used before is not accurate there
    from scipy.special import erf
    x = 1.0e-7
    naive = (erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * np.exp(-0.5 * x * x)) / x ** 2
    print(f"1 kernel: worst relative error {worst:.1e} for x = 1e-9 ... 5; the closed form at x = 1e-7 is off by "
          f"{abs(naive / reference_kernel(x) - 1.0):.1e}")
    assert abs(naive / reference_kernel(x) - 1.0) > 1.0e-3
    # continuity at the switch x = 0.5
    below, above = (float(softened_force_kernel(cp.asarray([0.5 + d]), 1.0)[0]) for d in (-1.0e-12, 1.0e-12))
    assert abs(above - below) < 1.0e-10 * above


def check_coincident_and_small():
    sim = make_sim()
    sink = make_sinks(sim, [1.0e9, 2.0e9], [0.0, 1.0e8], [[0.3, 0.2, 0.1]] * 2, smooth=True)
    acc = cp.asnumpy(sink._pair_accelerations())
    energy = sink.potential_energy_analytic()
    assert np.isfinite(acc).all() and np.isfinite(energy) and np.abs(acc).max() == 0.0, "coincident sinks"
    print(f"2 coincident sinks: acceleration 0, finite energy {energy:.6e}")
    for separation in (1.0e-9, 1.0e-6, 1.0e-3):
        for smooth in (True, False):
            sink = make_sinks(sim, [1.0e9, 2.0e9], [0.0, 0.0], [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]], smooth=smooth, eps_cusp=0.4)
            a = cp.asnumpy(sink._pair_accelerations())[0, 0]                         # sink 0 pulled towards sink 1
            s = 0.4 * np.sqrt(2.0) if smooth else 0.4
            leading = sim.G * 2.0e9 * np.sqrt(2.0 / np.pi) / (3.0 * s ** 3) * separation
            mean_density = (4.0 * np.pi / 3.0) * sim.G / (2.0 * BOX) ** 3 * 2.0e9 * separation
            assert abs((a + mean_density) / leading - 1.0) < 1.0e-5 * (1.0 + (separation / s) ** 2), \
                f"r = {separation}: a = {a}, expected {leading - mean_density}"
    print("3 very small separations (1e-9 ... 1e-3 kpc): linear in r, matches the leading term of the series")


def random_config(seed, n, with_reservoir):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-BOX, BOX, size=(n, 3))
    positions[0] = [BOX - 0.1, -BOX + 0.1, 0.0]
    positions[1] = [-BOX + 0.2, BOX - 0.15, 0.3]                                        # a pair across the periodic edges
    masses = rng.uniform(1.0e8, 3.0e9, size=n)
    reservoirs = rng.uniform(0.0, 2.0e9, size=n) if with_reservoir else np.zeros(n)
    return masses, reservoirs, positions


def check_third_law():
    sim = make_sim()
    for with_reservoir in (False, True):
        masses, reservoirs, positions = random_config(1, 5, with_reservoir)
        sink = make_sinks(sim, masses, reservoirs, positions, smooth=True)
        force = cp.asnumpy(sink.masses[:, None] * sink._pair_accelerations())
        scale = np.abs(force).max()
        residual = np.abs(force.sum(axis=0)).max() / scale
        print(f"4 smooth_force, reservoir {with_reservoir}: |sum m a| / max|m a| = {residual:.1e}")
        assert residual < 1.0e-13, "Newton's third law is violated for extended receivers"
    # point receivers: exact for equal source profiles (no reservoir), not in general
    masses, reservoirs, positions = random_config(2, 5, False)
    sink = make_sinks(sim, masses, reservoirs, positions, smooth=False)
    force = cp.asnumpy(sink.masses[:, None] * sink._pair_accelerations())
    assert np.abs(force.sum(axis=0)).max() / np.abs(force).max() < 1.0e-13
    masses, reservoirs, positions = random_config(2, 5, True)
    sink = make_sinks(sim, masses, reservoirs, positions, smooth=False)
    force = cp.asnumpy(sink.masses[:, None] * sink._pair_accelerations())
    asymmetry = np.abs(force.sum(axis=0)).max() / np.abs(force).max()
    print(f"4 point receivers, unequal profiles: |sum m a| / max|m a| = {asymmetry:.2e} (not claimed to vanish)")


def check_energy_derivative():
    sim = make_sim()
    h = 1.0e-5
    for smooth, with_reservoir in ((True, False), (True, True), (False, False)):
        masses, reservoirs, positions = random_config(3, 4, with_reservoir)
        sink = make_sinks(sim, masses, reservoirs, positions, smooth=smooth)
        acc = cp.asnumpy(sink._pair_accelerations())
        worst = 0.0
        for i in range(4):
            for axis in range(3):
                shifted = []
                for sign in (+1, -1):
                    p = positions.copy()
                    p[i, axis] += sign * h
                    shifted.append(make_sinks(sim, masses, reservoirs, p, smooth=smooth).potential_energy_analytic())
                numeric = -(shifted[0] - shifted[1]) / (2 * h) / (masses[i] + reservoirs[i])
                worst = max(worst, abs(numeric - acc[i, axis]) / np.abs(acc[i]).max())
        print(f"5 smooth_force={smooth}, reservoir {with_reservoir}: |a + dU/dx / m| / |a| = {worst:.1e} (finite differences)")
        assert worst < 1.0e-6, "the pair force is not the gradient of the pair energy"


def main():
    check_kernel()
    check_coincident_and_small()
    check_third_law()
    check_energy_derivative()
    print("PASS: softened pair force (stable small-x kernel, third law, derivative of the energy)")


if __name__ == "__main__":
    main()

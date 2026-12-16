"""Test: sink merging uses the same Gaussian energy model as the diagnostics (SinkNBody.merge_close_sinks).

 1 the energy lost in a merge equals (K + U) before - (K + U) after with U = potential_energy_analytic() (Gaussian pair sums
   plus the periodic mean-density term), smooth_force True and False, unequal masses and reservoir fractions
 2 the bound criterion is 1/2 mu v^2 < v_factor (-U_pair) with the mutual Gaussian energy of the pair, finite for coincident
   sinks; bound and unbound pairs on both sides of the analytic threshold, v_factor scales the threshold
 3 coincident sinks, a pair across the periodic edge, mass (BH and reservoir separately) and momentum conservation, the
   centre of mass is the total-mass weighted minimum-image point
 4 a zero merge limit is a no-op; invalid radius / v_factor / limit raise"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np
from scipy.special import erf

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 10.0
EPS_BH, EPS_RES = 0.5, 1.1


def make_sim():
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=32, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def make(sim, masses, reservoirs, positions, velocities, smooth):
    sink = SinkNBody(simulation=sim, N_sinks=len(masses), initial_masses=masses, initial_positions=positions,
                     initial_velocities=velocities, softening_bh=EPS_BH, softening_cusp=EPS_RES, smooth_force=smooth)
    sink.mass_res = cp.asarray(reservoirs, dtype=cp.float64)
    sink.masses = sink.mass_bh + sink.mass_res
    return sink


def pair_energy(G, r, m1, res1, m2, res2, smooth):
    """independent evaluation of the mutual Gaussian energy of two sinks (no self terms, no periodic term)"""
    def phi(r, s):
        return -G * (erf(r / (np.sqrt(2) * s)) / r if r > 0 else np.sqrt(2 / np.pi) / s)
    parts1, parts2 = ((m1, EPS_BH), (res1, EPS_RES)), ((m2, EPS_BH), (res2, EPS_RES))
    if smooth:
        return sum(ma * mb * phi(r, np.sqrt(ea ** 2 + eb ** 2)) for ma, ea in parts1 for mb, eb in parts2)
    u12 = (m1 + res1) * sum(mb * phi(r, eb) for mb, eb in parts2)
    u21 = (m2 + res2) * sum(ma * phi(r, ea) for ma, ea in parts1)
    return 0.5 * (u12 + u21)


def total_energy(sink):
    return float(sink.kinetic_energy()) + sink.potential_energy_analytic()


def check_energy_model():
    sim = make_sim()
    for smooth in (True, False):
        sink = make(sim, [2.0e9, 7.0e8, 1.0e9], [3.0e8, 0.0, 9.0e8],
                    [[1.0, 0.5, -0.2], [2.4, 0.9, 0.3], [-6.0, 4.0, 2.0]],
                    [[0.5, 0.0, 0.1], [-0.2, 0.3, 0.0], [0.0, -0.1, 0.2]], smooth)
        before = total_energy(sink)
        n, dE = sink.merge_close_sinks(r_merge=3.0, bound_check=False)
        after = total_energy(sink)
        print(f"1 smooth_force={smooth}: merged {n}, dE_diss {dE:.6e}, (K+U) before - after {before - after:.6e}, "
              f"difference {abs(dE - (before - after)) / abs(before):.1e} of |E|")
        assert n == 1 and abs(dE - (before - after)) <= 1.0e-12 * abs(before)
        assert abs(sink.E_diss_merge_total - dE) == 0.0


def check_bound_criterion():
    sim = make_sim()
    G = sim.G
    for smooth in (True, False):
        for (m1, r1, m2, r2, dist) in ((1.0e9, 0.0, 1.0e9, 0.0, 0.3), (2.0e9, 5.0e8, 5.0e8, 1.0e9, 0.8), (1.0e9, 0.0, 3.0e8, 2.0e8, 0.0)):
            U = pair_energy(G, dist, m1, r1, m2, r2, smooth)
            mu = (m1 + r1) * (m2 + r2) / (m1 + r1 + m2 + r2)
            v_crit = np.sqrt(2.0 * (-U) / mu)
            results = {}
            for label, factor, v_factor in (("below", 0.99, 1.0), ("above", 1.01, 1.0), ("above, v_factor 1.1", 1.01, 1.1),
                                            ("below, v_factor 0", 0.5, 0.0)):
                sink = make(sim, [m1, m2], [r1, r2], [[0.0, 0.0, 0.0], [dist, 0.0, 0.0]],
                            [[0.0, 0.0, 0.0], [0.0, factor * v_crit, 0.0]], smooth)
                results[label] = sink.merge_close_sinks(r_merge=2.0, v_factor=v_factor)[0]
            print(f"2 smooth_force={smooth}, r = {dist}: v_crit {v_crit:.3f}; merged below {results['below']}, above {results['above']}, "
                  f"above with v_factor 1.1 {results['above, v_factor 1.1']}, v_factor 0 {results['below, v_factor 0']}")
            assert results["below"] == 1 and results["above"] == 0
            assert results["above, v_factor 1.1"] == 1 and results["below, v_factor 0"] == 0


def check_conservation_and_geometry():
    sim = make_sim()
    for smooth in (True, False):
        masses, reservoirs = [2.0e9, 5.0e8], [3.0e8, 9.0e8]
        # across the periodic edge, unequal masses and reservoirs
        sink = make(sim, masses, reservoirs, [[BOX - 0.1, 0.5, 0.0], [-BOX + 0.2, 0.6, 0.2]],
                    [[0.3, 0.0, 0.0], [-0.1, 0.2, 0.0]], smooth)
        mom = cp.asnumpy((sink.masses[:, None] * sink.velocities).sum(axis=0))
        mbh, mres = float(sink.mass_bh.sum()), float(sink.mass_res.sum())
        m_tot = [masses[0] + reservoirs[0], masses[1] + reservoirs[1]]
        n, dE = sink.merge_close_sinks(r_merge=1.0, bound_check=False)
        assert n == 1 and sink.N == 1
        x = float(sink.positions[0, 0])
        expected_x = BOX - 0.1 + m_tot[1] / sum(m_tot) * 0.3                 # minimum image: x2 - x1 = +0.3 across the edge
        expected_x = (expected_x + BOX) % (2 * BOX) - BOX
        assert abs(x - expected_x) < 1.0e-9 and abs(x) > 0.5 * BOX, f"x = {x}, expected {expected_x}"
        mom_after = cp.asnumpy(sink.masses[0] * sink.velocities[0])
        assert np.abs(mom_after - mom).max() <= 1.0e-12 * np.abs(mom).max()
        assert abs(float(sink.mass_bh[0]) - mbh) <= 1.0e-6 and abs(float(sink.mass_res[0]) - mres) <= 1.0e-6
        assert abs(float(sink.mass_bh[0]) / mbh - 1.0) < 1e-15 and abs(float(sink.mass_res[0]) / mres - 1.0) < 1e-15
        # coincident distinct sinks: finite everything
        sink = make(sim, [1.0e9, 1.0e9], [0.0, 2.0e8], [[1.0, 2.0, 3.0]] * 2, [[0.0] * 3, [0.0] * 3], smooth)
        n, dE = sink.merge_close_sinks(r_merge=0.5)
        assert n == 1 and np.isfinite(dE) and np.allclose(cp.asnumpy(sink.positions)[0], [1.0, 2.0, 3.0], atol=1e-12)
    print("3 conservation (mass of BH and reservoir, momentum), minimum-image centre of mass, coincident sinks: ok")


def expect_error(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def check_limits():
    sim = make_sim()
    sink = make(sim, [1.0e9, 1.0e9], [0.0, 0.0], [[0.0] * 3, [0.1, 0.0, 0.0]], [[0.0] * 3] * 2, True)
    assert sink.merge_close_sinks(r_merge=1.0, bound_check=False, max_merges_per_call=0) == (0, 0.0) and sink.N == 2
    for kwargs in (dict(r_merge=0.0), dict(r_merge=-1.0), dict(r_merge=float("nan")), dict(r_merge_cells=0.0),
                   dict(r_merge=1.0, v_factor=-1.0), dict(r_merge=1.0, v_factor=float("nan")),
                   dict(r_merge=1.0, max_merges_per_call=-1), dict(r_merge=1.0, max_merges_per_call=1.5)):
        expect_error(lambda: sink.merge_close_sinks(**kwargs))
    assert sink.N == 2 and sink.E_diss_merge_total == 0.0
    print("4 max_merges_per_call = 0 is a no-op; invalid radius, v_factor and limit raise without changing the state")


def main():
    check_energy_model()
    check_bound_criterion()
    check_conservation_and_geometry()
    check_limits()
    print("PASS: merging (shared energy model, mutual-energy binding criterion, conservation, limits)")


if __name__ == "__main__":
    main()

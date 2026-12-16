"""Test: capture of collisionless particles by sinks (SinkNBody.accrete_from_baryons).

 1 minimum-image distance also for coordinates several box lengths outside the box (unwrapped initial conditions)
 2 the sink is chosen among the ELIGIBLE sinks (capture radius, bound in the softened BH + reservoir potential, angular
   momentum), not simply the closest one; a particle is accreted at most once (two coincident sinks)
 3 the binding criterion is the softened potential with its finite limit at zero separation
 4 mass, momentum and kinetic-energy bookkeeping; the complete particle population can be removed; the density cache is
   invalidated; gas and sinks in the list are skipped"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX, N_GRID, M_SINK, EPS = 8.0, 16, 1.0e9, 0.3
L = 2.0 * BOX


def make_sim():
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N_GRID, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def make_sinks(sim, positions, velocities=None, masses=None):
    n = len(positions)
    return SinkNBody(simulation=sim, N_sinks=n, initial_masses=masses or [M_SINK] * n, initial_positions=positions,
                     initial_velocities=velocities or [[0.0] * 3] * n, capture_radius=1.0, softening_bh=EPS, softening_cusp=0.6,
                     softening_length=EPS)


def make_particles(sim, positions, velocities, mass_each=1.0e6):
    n = len(positions)
    cp.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        stars = Baryons(sim, N_particles=n, total_mass=mass_each * n, init_profile="uniform")
    stars.positions = cp.asarray(positions, dtype=cp.float64)
    stars.velocities = cp.asarray(velocities, dtype=cp.float64)
    stars.invalidate_density_cache()
    return stars


def escape_speed(G, m_bh, m_res, r, eps_bh=EPS, eps_res=0.6):
    from scipy.special import erf
    def phi(m, eps):
        return -G * m * (erf(r / (np.sqrt(2) * eps)) / r if r > 0 else np.sqrt(2 / np.pi) / eps)
    return np.sqrt(-2.0 * (phi(m_bh, eps_bh) + phi(m_res, eps_res)))


def check_minimum_image():
    sim = make_sim()
    sink = make_sinks(sim, [[1.0, -2.0, 0.5]])
    offsets = [(0.2, 0.1, 0.0), (3 * L + 0.2, 0.1, 0.0), (-2 * L + 0.2, -2.0 * L + 0.1, 5 * L), (0.2 + 7 * L, 0.0, -4 * L)]
    positions = [[1.0 + o[0], -2.0 + o[1], 0.5 + o[2]] for o in offsets]
    stars = make_particles(sim, positions + [[1.0 + 3.0, -2.0, 0.5]], [[0.0] * 3] * (len(positions) + 1))   # the last one is far
    n = sink.accrete_from_baryons([stars])
    print(f"1 minimum image: {n} of {len(positions)} particles several boxes away accreted (the one 3 kpc away stays: {stars.N})")
    assert n == len(positions) and stars.N == 1


def check_eligibility_and_uniqueness():
    sim = make_sim()
    G = sim.G
    # A (fast, so the particle is unbound for it) is the closest sink; B at rest is the eligible one
    sink = make_sinks(sim, [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]], velocities=[[0.0, 300.0, 0.0], [0.0, 0.0, 0.0]])
    stars = make_particles(sim, [[0.35, 0.0, 0.0]], [[0.0, 0.0, 0.0]])
    sink.accrete_from_baryons([stars])
    gains = cp.asnumpy(sink.mass_res)
    print(f"2 closest sink unbound: reservoir gains {gains} (the particle goes to the eligible sink B)")
    assert stars.N == 0 and gains[0] == 0.0 and gains[1] == 1.0e6
    # both eligible: the closest takes it
    sink = make_sinks(sim, [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
    stars = make_particles(sim, [[0.35, 0.0, 0.0]], [[0.0] * 3])
    sink.accrete_from_baryons([stars])
    assert float(sink.mass_res[0]) == 1.0e6 and float(sink.mass_res[1]) == 0.0
    # two coincident sinks: every particle exactly once
    sink = make_sinks(sim, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rng = np.random.default_rng(1)
    positions = rng.uniform(-0.4, 0.4, size=(40, 3))
    stars = make_particles(sim, positions, np.zeros((40, 3)))
    n = sink.accrete_from_baryons([stars])
    assert n == 40 and stars.N == 0 and abs(float(sink.mass_res.sum()) - 40.0e6) < 1e-6, "a particle was accreted twice or not at all"
    # angular momentum criterion (heuristic): fast tangential motion is not captured although it is bound
    sink = make_sinks(sim, [[0.0, 0.0, 0.0]])
    r_tan = 0.9
    v_tan = 0.9 * escape_speed(G, M_SINK, 0.0, r_tan)
    stars = make_particles(sim, [[r_tan, 0.0, 0.0]], [[0.0, v_tan, 0.0]])
    L2, limit = (r_tan * v_tan) ** 2, G * M_SINK * 1.0
    n = sink.accrete_from_baryons([stars])
    print(f"2 angular momentum: bound (0.9 v_esc) but L^2 = {L2:.3e} > G M r_capture = {limit:.3e}: accreted {n}")
    assert L2 > limit and n == 0
    stars = make_particles(sim, [[r_tan, 0.0, 0.0]], [[0.0, 0.5 * v_tan, 0.0]])             # L^2 = 0.31 of the limit
    assert (r_tan * 0.5 * v_tan) ** 2 < limit and sink.accrete_from_baryons([stars]) == 1


def check_binding():
    sim = make_sim()
    G = sim.G
    for r in (0.0, 0.2, 0.6):
        v_esc = escape_speed(G, M_SINK, 0.0, r)
        results = []
        for factor in (0.98, 1.02):
            sink = make_sinks(sim, [[0.0, 0.0, 0.0]])
            direction = np.array([1.0, 0.0, 0.0]) if r > 0 else np.array([0.0, 0.0, 0.0])
            stars = make_particles(sim, [list(r * direction)], [[factor * v_esc, 0.0, 0.0] if r == 0 else [0.0, 0.0, 0.0]])
            if r > 0:                                              # radial velocity: no angular momentum
                stars.velocities = cp.asarray([[factor * v_esc, 0.0, 0.0]])
            results.append(sink.accrete_from_baryons([stars]))
        print(f"3 r = {r}: v_esc(softened) = {v_esc:.3f}: accreted at 0.98 v_esc {results[0]}, at 1.02 v_esc {results[1]}")
        assert results == [1, 0]
    assert np.isfinite(escape_speed(G, M_SINK, 0.0, 0.0))


def check_conservation():
    sim = make_sim()
    sink = make_sinks(sim, [[1.0, 2.0, 3.0], [-4.0, 0.0, 1.0]], velocities=[[1.0, 0.0, 0.0], [0.0, -2.0, 0.5]])
    rng = np.random.default_rng(5)
    centers = np.array([[1.0, 2.0, 3.0], [-4.0, 0.0, 1.0]])
    positions = np.concatenate([c + rng.uniform(-0.4, 0.4, size=(30, 3)) for c in centers] + [np.array([[6.0, 6.0, -6.0]])])
    velocities = np.concatenate([rng.normal(0, 2.0, size=(60, 3)), [[0.0, 0.0, 0.0]]])
    stars = make_particles(sim, positions, velocities)
    m_p = stars.m_particle
    p0 = cp.asnumpy((sink.masses[:, None] * sink.velocities).sum(axis=0)) + m_p * velocities.sum(axis=0)
    mass0 = float(sink.masses.sum()) + stars.N * m_p
    K0 = float(sink.kinetic_energy()) + 0.5 * m_p * (velocities ** 2).sum()
    cached = stars.deposit_to_grid().copy()
    n = sink.accrete_from_baryons([stars])
    p1 = cp.asnumpy((sink.masses[:, None] * sink.velocities).sum(axis=0)) + m_p * cp.asnumpy(stars.velocities).sum(axis=0)
    mass1 = float(sink.masses.sum()) + stars.N * m_p
    K1 = float(sink.kinetic_energy()) + 0.5 * m_p * float((stars.velocities ** 2).sum())
    print(f"4 {n} accreted: mass error {abs(mass1 / mass0 - 1):.1e}, momentum error {np.abs(p1 - p0).max() / np.abs(p0).max():.1e}, "
          f"E_diss_kin {sink.E_diss_kin_total:.6e} vs K lost {K0 - K1:.6e}")
    assert 0 < n < 61 and stars.N == 61 - n
    assert abs(mass1 / mass0 - 1) < 1e-14 and np.abs(p1 - p0).max() <= 1e-12 * np.abs(p0).max()
    assert abs(sink.E_diss_kin_total - (K0 - K1)) <= 1e-9 * abs(K0) and sink.E_diss_kin_total >= 0.0
    assert float(cp.abs(stars.deposit_to_grid() - cached).max()) > 0.0, "the density cache was not invalidated"
    assert abs(float(stars.deposit_to_grid().sum()) * sim.dV - stars.N * m_p) <= 1e-9 * stars.N * m_p

    # complete removal and calls with an empty population / other components
    sink = make_sinks(sim, [[0.0, 0.0, 0.0]])
    stars = make_particles(sim, rng.uniform(-0.3, 0.3, size=(25, 3)), np.zeros((25, 3)))
    gas = Fluid(simulation=sim, rho=cp.full((N_GRID,) * 3, 1.0e3), cs=10.0, name="gas")
    other = make_sinks(sim, [[5.0, 5.0, 5.0]])
    assert sink.accrete_from_baryons([stars, gas, other]) == 25
    assert stars.N == 0 and stars.positions.shape == (0, 3) and float(stars.deposit_to_grid().sum()) == 0.0
    assert sink.accrete_from_baryons([stars]) == 0
    stars.drift(1.0e-3, tuple(cp.zeros((N_GRID,) * 3) for _ in range(3)))          # an empty system can still be drifted
    print("4 complete removal: arrays empty, density zero, later calls and drift are harmless")


def main():
    check_minimum_image()
    check_eligibility_and_uniqueness()
    check_binding()
    check_conservation()
    print("PASS: particle accretion (minimum image, eligible-sink choice, softened binding, conservation)")


if __name__ == "__main__":
    main()

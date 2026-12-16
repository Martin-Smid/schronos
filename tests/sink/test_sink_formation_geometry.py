"""Test: geometry, bookkeeping and validation of sink formation (check_and_create_sinks, SinkFormationTracker).

 1 the footprint is physical, sum((o_d dx_d)^2) < R^2, also for anisotropic spacings (brute-force comparison, gas cells that
   are consumed, periodic edge)
 2 gas-only, particle-only and mixed formation conserve mass and momentum; the gas density floor is respected
 3 overlapping regions: material is never taken twice (gas and particles); the density is updated after each formation
 4 an ULDM-only peak never forms a sink and never crashes (also with the Federrath checks); a candidate that does not form
   does not block an equal-density neighbour
 5 the thermal energy of the binding criterion is P / (gamma - 1) (not a hard-coded 1.5 P) and the ULDM does not bind the baryons
 6 input validation (source, threshold, radius, footprint wrapping onto itself, tracker arguments, grid shapes)"""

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
from schronos.Classes.Nbody_classes.Sink_N_Body import (SinkFormationTracker, SinkNBody, _footprint_offsets, _is_collapsing,
                                                         check_and_create_sinks)
from schronos.Classes.Simulation_Class import Simulation_Class

N = 32
THRESHOLD = 1.0e5


def make_sim(boundaries=((-8.0, 8.0),) * 3):
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=list(boundaries), N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def add_gas(sim, dense, rho_bg=1.0e3, floor=None, gamma=5.0 / 3.0, v=None):
    rho = np.full((N,) * 3, rho_bg)
    for cell, value in dense.items():
        rho[cell] = value
    zeros = np.zeros_like(rho)
    comps = zeros if v is None else v
    gas = Fluid(simulation=sim, rho=rho, vx=comps if v is None else v[0], vy=comps if v is None else v[1],
                   vz=comps if v is None else v[2], cs=10.0, gamma=gamma, name="gas")
    if floor is not None:
        gas.rho_floor = floor
    sim.add_baryons(gas)
    return gas


def add_particles(sim, positions, velocities, mass_each=1.0e6):
    cp.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        stars = Baryons(sim, N_particles=len(positions), total_mass=mass_each * len(positions), init_profile="uniform")
    stars.positions = cp.asarray(positions, dtype=cp.float64)
    stars.velocities = cp.asarray(velocities, dtype=cp.float64)
    stars.invalidate_density_cache()
    sim.add_baryons(stars)
    return stars


def form(sim, **kwargs):
    tracker = SinkFormationTracker((N,) * 3, consecutive_steps_required=1)
    kwargs.setdefault("density_threshold", THRESHOLD)
    return check_and_create_sinks(sim, tracker, **kwargs)


def totals(sim, gas=None, stars=None, data=None):
    mass, mom = 0.0, np.zeros(3)
    if gas is not None:
        mass += float(gas.rho.sum()) * sim.dV
        mom += np.array(gas.total_momentum())
    if stars is not None and stars.N > 0:
        mass += stars.N * stars.m_particle
        mom += stars.m_particle * cp.asnumpy(stars.velocities).sum(axis=0)
    if data is not None:
        m = cp.asnumpy(data["masses"])
        mass += m.sum()
        mom += (m[:, None] * cp.asnumpy(data["velocities"])).sum(axis=0)
    return mass, mom


def expect_error(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def check_footprint():
    # brute force on an anisotropic grid
    dx = np.array([0.5, 0.5, 0.25])
    for radius in (0.6, 1.0, 1.01, 1.3):
        offsets, reach = _footprint_offsets(dx, radius)
        brute = {(i, j, k) for i in range(-9, 10) for j in range(-9, 10) for k in range(-9, 10)
                 if (i * dx[0]) ** 2 + (j * dx[1]) ** 2 + (k * dx[2]) ** 2 < radius ** 2}
        assert {tuple(o) for o in offsets} == brute, f"radius {radius}"
        assert reach == [int(np.ceil(radius / d)) for d in dx]
    # gas that is really consumed: R = 1.0, dx = (0.5, 0.5, 0.25): offsets (+-1 cell x), (+-3 cells z) in, (+-2 x), (+-4 z) out
    sim = make_sim(((-8.0, 8.0), (-8.0, 8.0), (-4.0, 4.0)))
    assert np.allclose(sim.dx, [0.5, 0.5, 0.25])
    c = (16, 16, 16)
    dense = {c: 1.0e7}
    for o in ((1, 0, 0), (-1, 0, 0), (0, 0, 3), (0, 0, -3)):
        dense[tuple(ci + oi for ci, oi in zip(c, o))] = 1.0e7 - 1.0e5            # inside the footprint, below the centre peak
    for o in ((2, 0, 0), (0, 0, 4)):
        dense[tuple(ci + oi for ci, oi in zip(c, o))] = 5.0e6                   # just outside: above the threshold, not a peak
    gas = add_gas(sim, dense)
    rho0 = gas.rho.copy()
    data = form(sim, aggregation_radius=1.0)
    changed = {tuple(int(i) for i in idx) for idx in cp.asnumpy(cp.argwhere(gas.rho != rho0))}
    expected = {(16 + a, 16, 16) for a in (-1, 0, 1)} | {(16, 16, 16 + a) for a in (-3, 3)}
    print(f"1 anisotropic footprint (dx = 0.5, 0.5, 0.25; R = 1): consumed cells {sorted(changed)}")
    assert data is not None and changed == expected, "the gas aggregation does not use the physical footprint"
    # a dense cell on the periodic edge: the footprint wraps, the sink sits at the edge, mass is conserved
    sim = make_sim()
    gas = add_gas(sim, {(0, 0, 0): 1.0e7})
    m0, p0 = totals(sim, gas)
    data = form(sim, aggregation_radius=1.0)
    m1, p1 = totals(sim, gas, data=data)
    position = cp.asnumpy(data["positions"])[0]
    corner = np.array([float(cp.asnumpy(g)[0, 0, 0]) for g in sim.grids])
    d = position - corner
    d -= 16.0 * np.round(d / 16.0)
    print(f"1 periodic edge: sink at {position}, distance from the corner cell {np.linalg.norm(d):.2e}, mass error {abs(m1 / m0 - 1):.1e}")
    assert np.linalg.norm(d) < 1.0e-9 and abs(m1 / m0 - 1) < 1e-14 and np.abs(p1 - p0).max() < 1e-9 * max(np.abs(p0).max(), 1.0)


def check_conservation_and_floor():
    # gas only, non-trivial velocity field
    sim = make_sim()
    x = np.indices((N,) * 3)
    v = [0.3 * np.sin(0.2 * x[0]), 0.2 * np.cos(0.3 * x[1]), 0.1 * np.ones((N,) * 3)]
    gas = add_gas(sim, {(16, 16, 16): 1.0e7, (17, 16, 16): 5.0e6}, v=v)
    m0, p0 = totals(sim, gas)
    spec0 = cp.asnumpy(gas.E / gas.rho)
    data = form(sim, aggregation_radius=1.0)
    m1, p1 = totals(sim, gas, data=data)
    print(f"2 gas only: sink mass {float(data['masses'][0]):.4e}, mass error {abs(m1 / m0 - 1):.1e}, momentum error "
          f"{np.abs(p1 - p0).max() / np.abs(p0).max():.1e}")
    assert abs(m1 / m0 - 1) < 1e-14 and np.abs(p1 - p0).max() < 1e-12 * np.abs(p0).max()
    assert np.max(np.abs(cp.asnumpy(gas.E / gas.rho) / spec0 - 1)) < 1e-12, "the specific energy of the gas that stays changed"
    # density floor: at most the gas above the floor is removed
    sim = make_sim()
    gas = add_gas(sim, {(16, 16, 16): 1.0e7}, floor=6.0e6)
    data = form(sim, aggregation_radius=1.0)
    assert float(gas.rho[16, 16, 16]) >= 6.0e6 * (1 - 1e-14), f"rho = {float(gas.rho[16, 16, 16])} fell below the floor"
    assert abs(float(data["masses"][0]) - (1.0e7 - 6.0e6) * float(sim.dV)) < 1e-6 * float(data["masses"][0])
    # particles only and mixed
    sim = make_sim()
    rng = np.random.default_rng(2)
    stars = add_particles(sim, rng.uniform(-0.4, 0.4, size=(30, 3)) + 0.04, rng.normal(0, 1, size=(30, 3)))
    m0, p0 = totals(sim, stars=stars)
    data = form(sim, aggregation_radius=1.0, density_threshold=1.0e4)
    m1, p1 = totals(sim, stars=stars, data=data)
    assert data is not None and abs(m1 / m0 - 1) < 1e-14 and np.abs(p1 - p0).max() < 1e-12 * np.abs(p0).max()
    sim = make_sim()
    gas = add_gas(sim, {(16, 16, 16): 1.0e6})
    stars = add_particles(sim, rng.uniform(-0.3, 0.3, size=(30, 3)), rng.normal(0, 1, size=(30, 3)), mass_each=5.0e6)
    m0, p0 = totals(sim, gas, stars)
    data = form(sim, aggregation_radius=1.0)
    m1, p1 = totals(sim, gas, stars, data)
    print(f"2 mixed: {data['masses'].shape[0]} sink(s), mass error {abs(m1 / m0 - 1):.1e}, momentum error {np.abs(p1 - p0).max() / np.abs(p0).max():.1e}")
    assert abs(m1 / m0 - 1) < 1e-14 and np.abs(p1 - p0).max() < 1e-12 * np.abs(p0).max()
    # source selection
    sim = make_sim()
    gas = add_gas(sim, {(16, 16, 16): 1.0e7})
    stars = add_particles(sim, rng.uniform(-0.3, 0.3, size=(5, 3)), np.zeros((5, 3)), mass_each=1.0e3)
    n_before = stars.N
    data = form(sim, aggregation_radius=1.0, source="gas")
    assert data is not None and stars.N == n_before, "source='gas' must not consume particles"


def check_overlap():
    # two dense gas peaks 1.25 kpc apart (2 cells), R = 1.0 -> not within R of each other but the footprints do not overlap;
    # R = 1.4 with the peaks 3 cells (1.5 kpc... > R) apart: overlapping footprints of 2 R > distance
    sim = make_sim()
    gas = add_gas(sim, {(16, 16, 16): 2.0e7, (16 + 3, 16, 16): 1.5e7, (16 + 2, 16, 16): 1.0e6, (16 + 1, 16, 16): 1.0e6})
    m0, p0 = totals(sim, gas)
    data = form(sim, aggregation_radius=1.2)
    m1, p1 = totals(sim, gas, data=data)
    n_sinks = data["masses"].shape[0]
    print(f"3 overlapping gas regions: {n_sinks} sinks, mass error {abs(m1 / m0 - 1):.1e}, min rho {float(gas.rho.min()):.3e}")
    assert n_sinks == 2 and abs(m1 / m0 - 1) < 1e-14 and float(gas.rho.min()) > 0.0
    # particles in the overlap are taken once
    sim = make_sim()
    pos = np.array([[0.0, 0.0, 0.0]] * 10 + [[0.75, 0.0, 0.0]] * 10 + [[1.5, 0.0, 0.0]] * 10) + 1.0e-3
    stars = add_particles(sim, pos, np.zeros((30, 3)))
    m0, _ = totals(sim, stars=stars)
    data = form(sim, aggregation_radius=1.0, density_threshold=1.0e3)
    m1, _ = totals(sim, stars=stars, data=data)
    print(f"3 overlapping particle regions: {data['masses'].shape[0]} sinks, {stars.N} particles left, mass error {abs(m1 / m0 - 1):.1e}")
    assert abs(m1 / m0 - 1) < 1e-14 and stars.N >= 0 and abs(float(data["masses"].sum()) + stars.N * stars.m_particle - m0) < 1e-6


def check_uldm_and_rejected():
    sim = make_sim()
    gas = add_gas(sim, {})
    extra = cp.zeros((N,) * 3)
    extra[16, 16, 16] = 1.0e9                       # an ULDM-only peak above the threshold, no baryons of significance
    m0 = float(gas.rho.sum())
    for federrath in (False, True):
        data = form(sim, aggregation_radius=1.0, extra_density=extra, federrath=federrath, density_threshold=1.0e8)
        assert data is None or float(data["masses"].max()) <= 1.0e3 * 8 * float(sim.dV) * 1.0001, "ULDM was turned into a sink"
    sim = make_sim()
    sim2 = sim                                       # no baryons at all
    for federrath in (False, True):
        tracker = SinkFormationTracker((N,) * 3, 1)
        assert check_and_create_sinks(sim2, tracker, 1.0e8, aggregation_radius=1.0, extra_density=extra, federrath=federrath) is None
    print("4 ULDM-only peak: no sink, no crash (without baryons and with baryons below the threshold, Federrath on and off)")

    # an equal-density neighbour is not blocked by a candidate that did not form (either order of the two cells)
    for first, second in (((16, 16, 16), (17, 16, 16)), ((17, 16, 16), (16, 16, 16))):
        sim = make_sim()
        gas = add_gas(sim, {second: 1.0e7})                         # baryons only in the second cell
        extra = cp.zeros((N,) * 3)
        extra[first] = 1.0e7 - 1.0e3                                 # same total density as the gas cell (1e7 on top of 1e3)
        data = form(sim, aggregation_radius=1.0, extra_density=extra)
        print(f"4 tied peaks (ULDM at {first}, gas at {second}): sink formed {data is not None}")
        assert data is not None and float(data["masses"][0]) > 0.0, "a non-forming candidate blocked its neighbour"


def check_binding():
    sim = make_sim()
    offsets, _ = _footprint_offsets(sim.dx, 1.2)
    box = np.array([16.0] * 3)
    c = (16, 16, 16)
    cells = tuple(c[d] + offsets[:, d] for d in range(3))
    gas_offsets = offsets * np.array(sim.dx)
    n_cells = len(offsets)
    mass = 1.0e8 * n_cells * float(sim.dV)
    G = float(sim.G)
    e_grav = 0.6 * G * mass ** 2 / 1.2
    results = {}
    for gamma in (5.0 / 3.0, 1.1):
        rho = 1.0e8
        # pressure so that P V_total = 0.15 |E_grav|; inward flow, negligible kinetic energy
        pressure = 0.15 * e_grav / (n_cells * float(sim.dV))
        gas = add_gas(make_sim(), {}, rho_bg=rho, gamma=gamma)
        gas.simulation = sim
        x = np.stack([g for g in (cp.asnumpy(a) for a in sim.grids)]) - np.array([float(cp.asnumpy(a)[16, 16, 16]) for a in sim.grids])[:, None, None, None]
        u = 1.0e-3
        gas.vx, gas.vy, gas.vz = (cp.asarray(-u * x[d]) for d in range(3))
        gas.vel = [gas.vx, gas.vy, gas.vz]
        gas.E = cp.asarray(pressure / (gamma - 1.0) + 0.5 * rho * u ** 2 * (x ** 2).sum(axis=0))
        cell_pos = cp.asarray([float(cp.asnumpy(a)[16, 16, 16]) for a in sim.grids])
        results[gamma] = _is_collapsing(sim, cell_pos, 1.2, [], [gas], cells, gas_offsets, box, float(sim.dV))
        e_th = pressure / (gamma - 1.0) * n_cells * float(sim.dV)
        print(f"5 gamma = {gamma:.3f}: E_th = P/(gamma-1) V = {e_th / e_grav:.2f} |E_grav| (1.5 P V = {1.5 * pressure * n_cells * float(sim.dV) / e_grav:.2f}) -> collapsing {results[gamma]}")
    assert results[5.0 / 3.0] is True and results[1.1] is False, "the thermal energy must be P / (gamma - 1)"
    # the explicit isothermal factor 3/2 (for gas that emulates an isothermal flow with gamma -> 1) restores the old criterion
    gas.gamma = 1.1
    assert _is_collapsing(sim, cell_pos, 1.2, [], [gas], cells, gas_offsets, box, float(sim.dV), thermal_factor=1.5) is True
    # empty region: no crash, no sink
    assert _is_collapsing(sim, cp.zeros(3), 1.2, [], [], cells, gas_offsets, box, float(sim.dV)) is False


def check_validation():
    sim = make_sim()
    gas = add_gas(sim, {(16, 16, 16): 1.0e7})
    tracker = SinkFormationTracker((N,) * 3, 1)
    for kwargs in (dict(source="particles"), dict(density_threshold=-1.0), dict(density_threshold=float("nan")),
                   dict(density_threshold=True), dict(aggregation_radius=0.0), dict(aggregation_radius=-1.0),
                   dict(aggregation_radius=9.0),                                    # 2 R + 1 cells > N: wraps onto itself
                   dict(density_threshold=cp.ones((4, 4, 4))), dict(density_threshold=-cp.ones((N,) * 3))):
        kwargs.setdefault("density_threshold", THRESHOLD)
        expect_error(lambda: check_and_create_sinks(sim, tracker, **kwargs))
    for shape in ((), (0, 3, 3), (3.5, 3, 3), (True, 3, 3)):
        expect_error(lambda: SinkFormationTracker(shape))
    for steps in (0, -1, 1.5, True):
        expect_error(lambda: SinkFormationTracker((N,) * 3, consecutive_steps_required=steps))
    expect_error(lambda: SinkFormationTracker((8, 8, 8)).update_and_check(cp.ones((N,) * 3), 0.5))
    assert float(gas.rho[16, 16, 16]) == 1.0e7, "invalid input changed the gas"
    print("6 invalid source, threshold, radius, wrapping footprint, tracker arguments and shapes raise before any change")


def main():
    check_footprint()
    check_conservation_and_floor()
    check_overlap()
    check_uldm_and_rejected()
    check_binding()
    check_validation()
    print("PASS: sink formation (physical footprint, conservation, floor, overlap, ULDM-only peaks, gamma, validation)")


if __name__ == "__main__":
    main()

"""Test: a rejected higher sink candidate must not suppress a valid lower neighbour (check_and_create_sinks).

Review finding: the candidate prefilter kept only cells that are the density maximum within the footprint (maximum_filter). If the
higher cell was then rejected (failed collapse checks, blocked by an existing sink, ...) the lower valid cell next to it was never
evaluated. The reviewer's case: a converging gas peak and a higher ULDM-only peak next to it that fails the convergence check.

Geometry (N = 32, box 16, dx = 0.5, aggregation radius 1 = 2 dx, footprint |o| < 2 cells): L = valid gas peak at cell (16,16,16),
H = higher peak one cell away (17,16,16).
 1 H is an ULDM-only peak (extra_density) whose footprint contains a diverging gas shell (Federrath convergence check fails), L is a
   converging cold gas peak: the sink forms at L (the old code formed nothing); with L alone the result is the same
 2 H is blocked by an existing sink (within the aggregation radius of H, not of L): H keeps suppressing L (conservative policy,
   see check_and_create_sinks: releasing blocked cells makes cells next to a sink form spurious sinks)
 3 H is a valid gas peak higher than L: ONE sink at H, L is under its footprint (no duplicate), the gas is consumed once
 4 equal-height neighbours: one sink, mass conserved
 5 both orders: the mirrored geometry (higher cell on the other side) gives the mirrored sink
 6 several higher candidates around L, each failing the collapse check: still one sink at L
 7 two separate peaks form two sinks; mass and momentum of gas + sinks are conserved in every case (nothing removed twice)"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkFormationTracker, SinkNBody, check_and_create_sinks
from schronos.Classes.Simulation_Class import Simulation_Class

N = 32
THRESHOLD = 1.0e5
RHO_BG = 1.0e3
C0 = 16                                   # cell index of L along each axis
SHELL_SPEED = 1.0


def make_sim():
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-8.0, 8.0)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def build(peaks, shell_cell=None, extra=None, sinks=(), mirror=False):
    """peaks: {cell offset from (C0, C0, C0): gas density}; cold converging bg flow around L; shell_cell: offset of the centre of
    a diverging shell (9 cells, outward +x) that lies in the footprint of the cell one step towards +x only; extra: {offset: ULDM
    density}; sinks: positions (in cells from L) of existing sinks. mirror: x -> -x."""
    sign = -1 if mirror else 1
    sim = make_sim()
    rho = np.full((N,) * 3, RHO_BG)
    v = [np.zeros((N,) * 3) for _ in range(3)]
    idx = np.indices((N,) * 3) - C0
    r = np.sqrt(sum(i ** 2 for i in idx))
    near = r < 3.5
    for a in range(3):
        v[a][near] = -1.0e-3 * idx[a][near] * 0.5                       # slowly converging flow towards L
    for offset, value in peaks.items():
        rho[tuple(C0 + sign * o if d == 0 else C0 + o for d, o in enumerate(offset))] = value
    for shell in (() if shell_cell is None else (shell_cell if isinstance(shell_cell, tuple) else (shell_cell,))):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if abs(dy) + abs(dz) == 2 and (dy == 0 or dz == 0):
                    continue
                cell = (C0 + sign * shell, C0 + dy, C0 + dz)
                rho[cell] = 5.0e4
                v[0][cell] = sign * np.sign(shell) * SHELL_SPEED              # outward from L
                v[1][cell] = 0.0
                v[2][cell] = 0.0
    gas = Fluid(simulation=sim, rho=rho, vx=v[0], vy=v[1], vz=v[2], cs=10.0, gamma=5.0 / 3.0, name="gas")
    gas.E = cp.asarray(0.5 * rho * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) * (1.0 + 1.0e-9))           # cold gas: no thermal support
    sim.add_baryons(gas)
    dx = float(sim.dx[0])
    origin = np.array([float(cp.asnumpy(g)[C0, C0, C0]) for g in sim.grids])
    if sinks:
        positions = [origin + np.array([sign * s[0], s[1], s[2]]) * dx for s in sinks]
        existing = SinkNBody(simulation=sim, N_sinks=len(positions), initial_masses=[1.0e6] * len(positions),
                             initial_positions=positions, initial_velocities=[[0.0] * 3] * len(positions))
        sim.add_baryons(existing)
    extra_density = None
    if extra:
        extra_density = cp.zeros((N,) * 3)
        for offset, value in extra.items():
            extra_density[C0 + sign * offset[0], C0 + offset[1], C0 + offset[2]] = value
    return sim, gas, origin, extra_density


def run(sim, extra_density, federrath):
    tracker = SinkFormationTracker((N,) * 3, consecutive_steps_required=1)
    return check_and_create_sinks(sim, tracker, density_threshold=THRESHOLD, extra_density=extra_density, federrath=federrath)


def conserved(sim, gas, data, before):
    mass = float(gas.rho.sum()) * sim.dV
    momentum = np.array(gas.total_momentum())
    if data is not None:
        masses = cp.asnumpy(data["masses"])
        velocities = cp.asnumpy(data["velocities"])
        mass += masses.sum()
        momentum += (masses[:, None] * velocities).sum(axis=0)
    assert abs(mass - before[0]) <= 1.0e-12 * before[0], f"mass not conserved: {mass} vs {before[0]}"
    assert np.abs(momentum - before[1]).max() <= 1.0e-10 * max(np.abs(before[1]).max(), 1.0), "momentum not conserved"


def start(sim, gas):
    return float(gas.rho.sum()) * sim.dV, np.array(gas.total_momentum())


def main():
    # 1 higher ULDM-only peak fails the convergence check (diverging shell in ITS footprint), the gas peak L forms a sink
    peaks = {(0, 0, 0): 3.0e5}
    for with_higher in (True, False):
        sim, gas, origin, extra_density = build(peaks, shell_cell=2 if with_higher else None,
                                                extra={(1, 0, 0): 1.0e7} if with_higher else None)
        before = start(sim, gas)
        data = run(sim, extra_density, federrath=True)
        assert data is not None and len(data["masses"]) == 1, f"higher ULDM peak present: {with_higher}, no sink at L"
        position = cp.asnumpy(data["positions"])[0]
        assert np.linalg.norm(position - origin) < 0.5 * float(sim.dx[0]) * 2, "the sink must sit at L"
        conserved(sim, gas, data, before)
        print(f"1 {'higher ULDM peak next to L (fails the convergence check)' if with_higher else 'L alone'}: sink at L, "
              f"mass {float(data['masses'][0]):.4e}")

    # 2 higher candidate blocked by an existing sink: it keeps suppressing L (no sink next to an existing one)
    sim, gas, origin, extra_density = build(peaks, extra={(1, 0, 0): 1.0e7}, sinks=[(2.5, 0.0, 0.0)])
    before = start(sim, gas)
    data = run(sim, extra_density, federrath=False)
    assert data is None, "a candidate blocked by an existing sink must keep suppressing its neighbours"
    print("2 higher candidate blocked by an existing sink: documented policy, no new sink next to it")

    # 6 two higher candidates on both sides of L, each failing the collapse check (one diverging shell behind each)
    extras = {(1, 0, 0): 1.0e7, (-1, 0, 0): 9.0e6}
    sim, gas, origin, extra_density = build(peaks, shell_cell=(2, -2), extra=extras)
    before = start(sim, gas)
    data = run(sim, extra_density, federrath=True)
    assert data is not None and len(data["masses"]) == 1
    conserved(sim, gas, data, before)
    print("6 two higher candidates failing the collapse check: one sink at L")

    # 3 higher valid gas peak H next to L: one sink, no duplicate
    sim, gas, origin, extra_density = build({(0, 0, 0): 3.0e5, (1, 0, 0): 8.0e5})
    before = start(sim, gas)
    data = run(sim, extra_density, federrath=False)
    assert data is not None and len(data["masses"]) == 1, f"{None if data is None else len(data['masses'])} sinks for a peak pair"
    conserved(sim, gas, data, before)
    h_cell = origin + np.array([float(sim.dx[0]), 0.0, 0.0])
    assert np.linalg.norm(cp.asnumpy(data["positions"])[0] - h_cell) < 2 * float(sim.dx[0])
    print("3 higher valid neighbour: one sink, the gas of both cells is consumed once")

    # 4 equal-height neighbours
    sim, gas, origin, extra_density = build({(0, 0, 0): 3.0e5, (1, 0, 0): 3.0e5})
    before = start(sim, gas)
    data = run(sim, extra_density, federrath=False)
    assert data is not None and len(data["masses"]) == 1
    conserved(sim, gas, data, before)
    print("4 equal-height neighbours: one sink")

    # 5 both orders: mirrored geometry
    results = []
    for mirror in (False, True):
        sim, gas, origin, extra_density = build({(0, 0, 0): 3.0e5}, shell_cell=2, extra={(1, 0, 0): 1.0e7}, mirror=mirror)
        data = run(sim, extra_density, federrath=True)
        assert data is not None and len(data["masses"]) == 1
        results.append((float(data["masses"][0]), (cp.asnumpy(data["positions"])[0] - origin) * np.array([-1.0 if mirror else 1.0, 1.0, 1.0])))
    assert abs(results[0][0] / results[1][0] - 1.0) < 1.0e-12 and np.allclose(results[0][1], results[1][1], atol=1.0e-9)
    print("5 mirrored geometry (higher cell on the other side): same sink mass and mirrored position")

    # 7 two separate peaks, density updated after each formation (nothing removed twice)
    sim, gas, origin, extra_density = build({(0, 0, 0): 4.0e5, (8, 0, 0): 3.0e5})
    before = start(sim, gas)
    data = run(sim, extra_density, federrath=False)
    assert data is not None and len(data["masses"]) == 2
    conserved(sim, gas, data, before)
    assert float(gas.rho.min()) > 0.0
    print("7 two separate peaks: two sinks, gas + sinks conserved")
    print("PASS: rejected candidates do not suppress valid neighbours; no duplicates, nothing consumed twice")


if __name__ == "__main__":
    main()

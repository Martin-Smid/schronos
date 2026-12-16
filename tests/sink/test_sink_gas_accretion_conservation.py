"""Test: SinkNBody.accrete_from_gas allocates the gas of shared cells conservatively.

Before the fix every sink limited its request to the gas of a cell on its own; with several sinks on the same cells the sum of
the requests exceeded the gas, the final floor clipping put the gas back and the sinks kept the mass: gas + sink mass was
not conserved. Now the requests of all sinks are summed per unique cell, each cell gives at most what it has above rho_floor
and the sinks share it in proportion to their requests.

Checks (mass and momentum of gas + sinks before and after): one sink in uniform gas (unsaturated and saturated), two
coincident sinks, partially overlapping stencils, non-zero and zero density floor with vacuum cells, an extremely large
request, a sink across the periodic boundary, sinks with different velocities, permutation invariance, energy booking,
and the explicit errors (negative / NaN dt, singular Bondi rates, sound_speed in local mode)."""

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
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

N, BOX = 16, 20.0
SHAPE = (N,) * 3
CS = 10.0


def make(masses, positions, velocities, rho_floor=1.0e-12, rho=None, gas_v=(0.5, -0.3, 0.2), vacuum=None):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(0, BOX)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
    x, y, z = [cp.asarray(g) for g in sim.grids]
    rho = 1.0e3 * (1.0 + 0.3 * cp.sin(x) * cp.cos(y)) if rho is None else rho
    gas = Fluid(simulation=sim, rho=rho, vx=gas_v[0] + 0.1 * y, vy=gas_v[1] - 0.1 * x, vz=gas_v[2] + 0.0 * z, cs=CS,
                   gamma=5.0 / 3.0, name="gas")
    gas.rho_floor = float(rho_floor)
    if vacuum is not None:
        gas.rho[vacuum] = 0.0
        gas.E[vacuum] = 0.0
    sink = SinkNBody(simulation=sim, N_sinks=len(masses), initial_masses=masses, initial_positions=positions,
                     initial_velocities=velocities)
    return sim, gas, sink


def totals(sim, gas, sink):
    mass = float(gas.rho.sum()) * sim.dV + float(sink.masses.sum())
    mom = np.array(gas.total_momentum()) + cp.asnumpy((sink.masses[:, None] * sink.velocities).sum(axis=0))
    return mass, mom


def check_conservation(sim, gas, sink, dt, label, expect_saturated=None):
    m0, p0 = totals(sim, gas, sink)
    gas_mass0 = float(gas.rho.sum()) * sim.dV
    floor = gas.rho_floor
    got = sink.accrete_from_gas(gas, dt=dt, sound_speed=CS)
    m1, p1 = totals(sim, gas, sink)
    lost = gas_mass0 - float(gas.rho.sum()) * sim.dV
    scale = max(abs(p0).max(), 1.0)
    print(f"{label}: accreted {got:.6e}, gas lost {lost:.6e}, mass error {abs(m1 - m0) / m0:.1e}, "
          f"momentum error {abs(p1 - p0).max() / scale:.1e}, min rho {float(gas.rho.min()):.3e}")
    assert got > 0.0, f"{label}: nothing accreted"
    assert abs(m1 - m0) <= 1.0e-12 * m0, f"{label}: gas + sink mass is not conserved"
    assert abs(lost - got) <= 1.0e-12 * gas_mass0, f"{label}: gas loss differs from sink gain"      # difference of two large sums
    assert abs(p1 - p0).max() <= 1.0e-10 * scale, f"{label}: gas + sink momentum is not conserved"
    assert float(gas.rho.min()) >= floor * (1.0 - 1.0e-12), f"{label}: density below the floor"
    assert bool(cp.isfinite(gas.rho).all()) and bool(cp.isfinite(gas.E).all()), f"{label}: NaN / inf in the gas state"
    return got


def check_cases():
    # one sink: small step (unsaturated) and large step (saturated, cells drained to the floor)
    for dt, label in ((1.0e-8, "one sink, unsaturated"), (1.0e-3, "one sink, saturated")):
        sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.4, 0.1, -0.2]])
        check_conservation(sim, gas, sink, dt, label)
    sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.4, 0.1, -0.2]])
    spec0 = cp.asnumpy(gas.E / gas.rho)
    sink.accrete_from_gas(gas, dt=1.0e-8, sound_speed=CS)
    assert np.max(np.abs(cp.asnumpy(gas.E / gas.rho) / spec0 - 1.0)) < 1.0e-12, "specific energy of the remaining gas changed"

    # two coincident sinks of different mass: shares in proportion to their requests (~ M^2), identical cells
    sim, gas, sink = make([1.0e9, 2.0e9], [[10.3, 10.2, 10.1]] * 2, [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    check_conservation(sim, gas, sink, 1.0e-3, "two coincident sinks (saturated)")
    gains = cp.asnumpy(sink.mass_res)
    assert abs(gains[1] / gains[0] - 4.0) < 1.0e-9, f"shares are not proportional to the requests: {gains[1] / gains[0]}"

    # partially overlapping stencils, saturated and not
    for dt in (1.0e-8, 1.0e-3):
        sim, gas, sink = make([1.0e9, 5.0e8], [[10.3, 10.2, 10.1], [11.0, 10.9, 10.6]], [[0.1, 0.0, 0.0], [-0.3, 0.2, 0.0]])
        check_conservation(sim, gas, sink, dt, f"overlapping stencils, dt={dt:g}")

    # zero floor with vacuum cells inside the stencil, and a large floor
    vac = (slice(8, 9), slice(8, 9), slice(8, 9))
    sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.0, 0.0, 0.0]], rho_floor=0.0, vacuum=vac)
    got = check_conservation(sim, gas, sink, 1.0e-3, "zero floor, vacuum cell")
    assert float(gas.rho[vac].max()) == 0.0, "vacuum cell changed"
    sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.0, 0.0, 0.0]], rho_floor=500.0)
    check_conservation(sim, gas, sink, 1.0e-3, "floor 500")

    # extremely large request
    sim, gas, sink = make([1.0e9, 1.0e9], [[10.3, 10.2, 10.1], [10.3, 10.2, 10.1]], [[0.0] * 3, [0.0] * 3], rho_floor=1.0e-3)
    check_conservation(sim, gas, sink, 1.0e12, "huge dt")

    # periodic boundary: the stencil wraps around the box edge
    sim, gas, sink = make([1.0e9], [[-0.3, 20.4, 0.2]], [[0.1, 0.2, 0.3]])
    check_conservation(sim, gas, sink, 1.0e-3, "sink across the periodic boundary")
    n_changed = int((gas.rho != 1.0e3 * (1.0 + 0.3 * cp.sin(cp.asarray(sim.grids[0])) * cp.cos(cp.asarray(sim.grids[1])))).sum())
    assert n_changed == 8, f"the stencil should touch 8 cells on both sides of the edge, touched {n_changed}"

    # different sink velocities (momentum of the eaten gas goes into each sink's own velocity)
    sim, gas, sink = make([1.0e9, 1.0e9], [[5.3, 5.2, 5.1], [15.0, 15.1, 15.2]], [[1.0, 0.0, 0.0], [-1.0, 0.5, 0.0]])
    check_conservation(sim, gas, sink, 1.0e-3, "different velocities")


def check_permutation():
    args = dict(positions=[[10.3, 10.2, 10.1], [11.0, 10.9, 10.6], [10.6, 10.5, 10.3]],
                velocities=[[0.1, 0.0, 0.0], [-0.3, 0.2, 0.0], [0.0, 0.0, 0.4]])
    masses = [1.0e9, 5.0e8, 7.0e8]
    sim, gas, sink = make(masses, **args)
    sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS)
    order = [2, 0, 1]
    sim2, gas2, sink2 = make([masses[i] for i in order], [args["positions"][i] for i in order],
                             [args["velocities"][i] for i in order])
    sink2.accrete_from_gas(gas2, dt=1.0e-3, sound_speed=CS)
    rho_diff = float(cp.abs(gas.rho - gas2.rho).max() / gas.rho.max())
    gains, gains2 = cp.asnumpy(sink.mass_res), cp.asnumpy(sink2.mass_res)
    gain_diff = np.abs(gains[order] - gains2).max() / gains.max()
    v_diff = np.abs(cp.asnumpy(sink.velocities)[order] - cp.asnumpy(sink2.velocities)).max()
    print(f"permutation: max rho difference {rho_diff:.1e}, sink gain difference {gain_diff:.1e}, velocity difference {v_diff:.1e}")
    assert rho_diff < 1.0e-12 and gain_diff < 1.0e-12 and v_diff < 1.0e-12, "the result depends on the order of the sinks"


def check_energy_booking():
    sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.4, 0.1, -0.2]])
    E0 = float(gas.E.sum()) * sim.dV
    K0 = float(sink.kinetic_energy())
    sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS)
    removed = E0 - float(gas.E.sum()) * sim.dV
    dK = float(sink.kinetic_energy()) - K0
    print(f"energy booking: grid lost {removed:.6e}, sink K change {dK:.6e}, E_diss_kin {sink.E_diss_kin_total:.6e}")
    assert abs(sink.E_diss_kin_total - (removed - dK)) <= 1.0e-9 * abs(removed), "E_diss_kin differs from lost grid energy - dK"
    assert sink.E_diss_kin_total > 0.0 and sink.E_diss_kin_last == sink.E_diss_kin_total


def expect_error(function, text=None):
    try:
        function()
    except ValueError as error:
        assert text is None or text in str(error), f"unexpected message: {error}"
        return
    raise AssertionError("ValueError expected")


def check_errors():
    sim, gas, sink = make([1.0e9], [[10.3, 10.2, 10.1]], [[0.0] * 3])
    rho0, mass0 = gas.rho.copy(), sink.masses.copy()
    for bad in (-1.0e-3, float("nan"), float("inf")):
        expect_error(lambda: sink.accrete_from_gas(gas, dt=bad, sound_speed=CS))
    assert sink.accrete_from_gas(gas, dt=0.0, sound_speed=CS) == 0.0
    assert bool((gas.rho == rho0).all()) and bool((sink.masses == mass0).all()), "invalid or zero dt changed the state"
    expect_error(lambda: sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=0.0), "singular")
    expect_error(lambda: sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS, lam=-1.0))
    expect_error(lambda: sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS, lam=float("nan")))
    # local mode: explicit sound_speed is rejected, a singular denominator raises (cold gas at rest relative to the sink)
    sink.bondi_local = True                       # instance attribute: the class default stays False
    expect_error(lambda: sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS), "bondi_local")
    gas.vx, gas.vy, gas.vz = gas.vx * 0.0, gas.vy * 0.0, gas.vz * 0.0
    gas.vel = [gas.vx, gas.vy, gas.vz]
    gas.E = gas.rho * 0.0
    expect_error(lambda: sink.accrete_from_gas(gas, dt=1.0e-3), "singular")
    print("errors: negative / NaN / inf dt, singular rates and sound_speed in local mode are rejected without changing the state")


def main():
    check_cases()
    check_permutation()
    check_energy_booking()
    check_errors()
    print("PASS: gas accretion allocates shared cells conservatively (mass and momentum of gas + sinks)")


if __name__ == "__main__":
    main()

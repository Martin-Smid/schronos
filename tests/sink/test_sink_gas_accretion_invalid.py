"""Test: SinkNBody.accrete_from_gas with invalid or degenerate gas states (the shared-cell allocation itself is tested in
test_sink_gas_accretion_conservation.py and is not changed).

 1 negative touched density: ValueError before any change (a negative density would turn a positive request into a negative one
   and the gas would GAIN mass); a negative density OUTSIDE the stencil is not touched and does not matter
 2 non-finite touched density / energy / velocity: ValueError before any change
 3 an overflowing request (dt = 1e300, the review saw a silent zero accretion): ValueError, nothing changed; a large but finite
   request (cells saturate at their mass) still conserves mass and momentum
 4 zero available gas (rho = 0 or rho = rho_floor): no accretion, no exception, state unchanged, with and without bondi_local
 5 bondi_local in exact vacuum: no exception (the singular denominator is only evaluated where there is gas); cold gas at rest
   relative to a sink that touches it is still a singular rate and raises
 6 after every failure: gas rho, E, v and all sink arrays, counters and history are bitwise unchanged"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from test_sink_gas_accretion_conservation import CS, N, check_conservation, make

POSITION = [[10.3, 10.2, 10.1]]
VELOCITY = [[0.4, 0.1, -0.2]]
STENCIL = (slice(5, 9),) * 3            # cells 5..8 of 16 (dx = 1.25): contains the stencil of a sink at 10.3 / 1.25 = 8.2 -> cells 8, 9


def snapshot(sim, gas, sink):
    arrays = {"rho": gas.rho, "E": gas.E, "vx": gas.vx, "vy": gas.vy, "vz": gas.vz, "mass_bh": sink.mass_bh, "mass_res": sink.mass_res,
              "masses": sink.masses, "velocities": sink.velocities, "mass_bh_pending": sink.mass_bh_pending}
    return ({k: cp.asnumpy(v).copy() for k, v in arrays.items()},
            (sink.total_accreted_mass, len(sink.accretion_history), sink.E_diss_kin_total, sink.E_diss_kin_last))


def unchanged(before, after):
    return (all(np.array_equal(before[0][k], after[0][k], equal_nan=True) for k in before[0]) and before[1] == after[1])


def expect_failure(sim, gas, sink, label, **kwargs):
    before = snapshot(sim, gas, sink)
    try:
        sink.accrete_from_gas(gas, **kwargs)
    except ValueError as error:
        assert unchanged(before, snapshot(sim, gas, sink)), f"{label}: the state changed although the call raised"
        return str(error)
    raise AssertionError(f"{label}: ValueError expected")


def touched_cell(sim, sink):
    """Index of the lower corner cell of the CIC stencil of the (first) sink."""
    position = cp.asnumpy(sink.positions)[0]
    return tuple(int(np.floor((position[d] - sim.boundaries[d][0]) / sim.dx[d])) % N for d in range(3))


def main():
    # 1 negative density in a touched cell
    sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
    cell = touched_cell(sim, sink)
    gas.rho[cell] = -5.0
    message = expect_failure(sim, gas, sink, "negative density", dt=1.0e-3, sound_speed=CS)
    print(f"1 negative touched density: {message}")
    sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
    gas.rho[0, 0, 0] = -5.0                                                       # far from the sink: not touched, not an error
    mass_before = float(gas.rho.sum()) * sim.dV + float(sink.masses.sum())
    assert sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=CS) > 0.0
    assert abs(float(gas.rho.sum()) * sim.dV + float(sink.masses.sum()) - mass_before) <= 1.0e-12 * mass_before
    assert float(gas.rho[0, 0, 0]) == -5.0, "an untouched cell must not be modified"

    # 2 non-finite touched values
    for name, value in (("rho", float("nan")), ("rho", float("inf")), ("E", float("nan")), ("vx", float("inf")), ("vz", float("nan"))):
        sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
        getattr(gas, name)[touched_cell(sim, sink)] = value
        message = expect_failure(sim, gas, sink, f"{name} = {value}", dt=1.0e-3, sound_speed=CS)
    print("2 NaN / inf in a touched rho, E, vx, vz: ValueError, nothing changed")

    # 3 overflowing request
    sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
    message = expect_failure(sim, gas, sink, "dt = 1e300", dt=1.0e300, sound_speed=CS)
    print(f"3 dt = 1e300: {message}")
    sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
    expect_failure(sim, gas, sink, "tiny sound speed", dt=1.0, sound_speed=1.0e-120)
    sim, gas, sink = make([1.0e9], POSITION, VELOCITY)
    check_conservation(sim, gas, sink, 1.0e100, "huge finite dt (cells saturate)")         # finite: cells give all they have, conserved

    # 4 zero available gas
    for label, rho_value, floor in (("rho = 0, no floor", 0.0, 0.0), ("rho = floor", 1.0e-6, 1.0e-6)):
        for local in (False, True):
            sim, gas, sink = make([1.0e9], POSITION, VELOCITY, rho_floor=floor, gas_v=(0.0, 0.0, 0.0))
            gas.rho[...] = rho_value                                  # the constructor needs rho > 0, so the vacuum is set afterwards
            gas.E[...] = 0.0 if rho_value == 0.0 else gas.E
            sink.bondi_local = local
            before = snapshot(sim, gas, sink)
            result = sink.accrete_from_gas(gas, dt=1.0e-3, sound_speed=None if local else CS)
            assert result == 0.0 and unchanged(before, snapshot(sim, gas, sink)), f"{label}, local={local}: state changed"
    print("4 zero available gas (vacuum, rho = floor), constant and local Bondi: returns 0.0, state unchanged")

    # 5 local Bondi in exact vacuum with a stationary sink; a sink touching cold gas at rest is singular
    sim, gas, sink = make([1.0e9], POSITION, [[0.0, 0.0, 0.0]], rho_floor=0.0, gas_v=(0.0, 0.0, 0.0))
    gas.rho[...] = 0.0
    gas.E[...] = 0.0
    gas.vx[...], gas.vy[...], gas.vz[...] = 0.0, 0.0, 0.0
    sink.bondi_local = True
    assert sink.accrete_from_gas(gas, dt=1.0e-3) == 0.0
    sim, gas, sink = make([1.0e9], POSITION, [[0.0, 0.0, 0.0]], rho_floor=0.0, gas_v=(0.0, 0.0, 0.0))
    gas.rho[...] = 5.0
    gas.vx[...], gas.vy[...], gas.vz[...] = 0.0, 0.0, 0.0
    gas.E[...] = 0.0                                                              # cold gas at rest relative to the sink
    sink.bondi_local = True
    message = expect_failure(sim, gas, sink, "cold gas at rest", dt=1.0e-3)
    print(f"5 local Bondi: stationary sink in exact vacuum returns 0.0; cold resting gas still raises: {message[:70]}...")
    print("PASS: gas accretion rejects invalid touched cells and overflowing requests before any change, and treats vacuum as no accretion")


if __name__ == "__main__":
    main()

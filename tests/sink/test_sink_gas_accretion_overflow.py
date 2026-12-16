"""Test: accrete_from_gas rejects a request that is finite per sink but overflows when the requests of several sinks are summed per cell.

Four coincident sinks each request ~0.5e308 from the same cell; the per-cell sum is inf. Before the fix the cell then gave nothing
(share = available / inf = 0) and the call returned a smaller mass without any message. Now ValueError and nothing is changed."""

from pathlib import Path
import io
import sys
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(0, 20)] * 3, N=16, total_time=0.01, h=1e-3)
    gas = Fluid(simulation=sim, rho=1e3 * cp.ones((16,) * 3), cs=10.0)
    sinks = SinkNBody(sim, 4, [1e9] * 4, [[10.3, 10.2, 10.1]] * 4, np.zeros((4, 3)))
    factor = 4 * np.pi * np.exp(1.5) / 4 * (float(sim.G) * 1e9) ** 2 / 10.0 ** 3
    dt = 1.2e308 / (factor * 1e3)                      # one request is finite, the sum over four sinks is not
    rho0, masses0 = gas.rho.copy(), sinks.masses.copy()
    try:
        sinks.accrete_from_gas(gas, dt, sound_speed=10.0)
    except ValueError as error:
        assert "summed request of several sinks overflows" in str(error), error
        print("ValueError:", str(error)[:100])
    else:
        raise AssertionError("an overflowing per-cell sum of requests was accepted")
    assert bool(cp.array_equal(gas.rho, rho0)) and bool(cp.array_equal(sinks.masses, masses0)), "state changed by a rejected call"
    print("PASS: the summed request of several sinks overflows -> ValueError, nothing changed")

    # A finite request can still overflow when converted into momentum.
    gas.vx.fill(1e308)
    energy0 = gas.E.copy()
    before = [a.copy() for a in (sinks.mass_bh, sinks.mass_res, sinks.mass_bh_pending,
                                 sinks.mass_res_pending, sinks.velocities, sinks.velocity_pending)]
    try:
        sinks.accrete_from_gas(gas, 1e-3, sound_speed=10.0)
    except ValueError as error:
        assert "transfer" in str(error), error
    else:
        raise AssertionError("an overflowing momentum transfer was accepted")
    assert cp.array_equal(gas.rho, rho0) and cp.array_equal(gas.E, energy0)
    assert all(cp.array_equal(a, b) for a, b in zip(before, (sinks.mass_bh, sinks.mass_res, sinks.mass_bh_pending,
                                                            sinks.mass_res_pending, sinks.velocities, sinks.velocity_pending)))
    assert sinks.total_accreted_mass == sinks.E_diss_kin_total == 0.0 and not sinks.accretion_history

    gas.vx.fill(0.0)
    assert sinks.accrete_from_gas(gas, 1e-23, sound_speed=10.0) == 0.0
    assert cp.array_equal(gas.rho, rho0) and cp.array_equal(gas.E, energy0)
    assert sinks.total_accreted_mass == 0.0 and not sinks.accretion_history
    print("PASS: momentum overflow is rejected atomically and sub-resolution gas loss is never credited")


if __name__ == "__main__":
    main()

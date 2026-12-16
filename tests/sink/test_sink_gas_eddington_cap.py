"""Test: optional Eddington cap of the Bondi accretion (SinkNBody.accrete_from_gas(eddington_limit=True)).

Mdot_Edd = 4 pi G M m_p / (eps sigma_T c) with M = BH + reservoir (the mass of the Bondi rate), in code units (astropy constants).
a) default (cap off): the result equals the one recorded before the cap existed (reference below, relative 1e-12).
b) cap on: every sink accretes at most dt Mdot_Edd; a sink whose Bondi request is below the cap is unchanged; gas + sink mass
   and momentum are conserved (the cap scales the requests, the allocation between sinks stays exact).
c) invalid use: use_units=False with the cap on, a non-positive efficiency, a non-bool flag raise ValueError and change nothing."""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np
from astropy import constants

from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

N, BOX = 16, 20.0
CS, DT = 1.0, 2.0e-8                               # unsaturated cells (a cell holds ~2e3 Msun); heavy sinks request far above the Eddington rate
MASSES = [1.0e9, 3.0e8, 1.0e6]                     # capped, capped, below the cap
POSITIONS = [[5.3, 5.2, 5.1], [14.3, 5.2, 5.1], [10.3, 15.2, 15.1]]
VELOCITIES = [[0.4, 0.1, -0.2], [0.0, 0.2, 0.0], [-0.1, 0.0, 0.3]]
# recorded with the code of commit 748bf89 (before the cap existed), same setup, default arguments
REFERENCE_DM = [3916.937537431717, 562.1595401763916, 0.006554206251166761]


def make(use_units=True):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(0, BOX)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                               use_gravity=True, use_units=use_units, use_sponge=False, self_int=False)
    x, y, z = [cp.asarray(g) for g in sim.grids]
    rho = 1.0e3 * (1.0 + 0.3 * cp.sin(x) * cp.cos(y))
    gas = Fluid(simulation=sim, rho=rho, vx=0.5 + 0.1 * y, vy=-0.3 - 0.1 * x, vz=0.2 + 0.0 * z, cs=CS, gamma=5.0 / 3.0, name="gas")
    gas.rho_floor = 1.0e-12
    sink = SinkNBody(simulation=sim, N_sinks=len(MASSES), initial_masses=MASSES, initial_positions=POSITIONS,
                     initial_velocities=VELOCITIES)
    return sim, gas, sink


def totals(sim, gas, sink):
    mass = float(gas.rho.sum()) * sim.dV + float(sink.masses.sum())
    mom = np.array(gas.total_momentum()) + cp.asnumpy((sink.masses[:, None] * sink.velocities).sum(axis=0))
    return mass, mom


def run(**kwargs):
    sim, gas, sink = make()
    m0, p0 = totals(sim, gas, sink)
    before = cp.asnumpy(sink.masses).copy()
    sink.accrete_from_gas(gas, dt=DT, sound_speed=CS, **kwargs)
    m1, p1 = totals(sim, gas, sink)
    return sim, cp.asnumpy(sink.masses) - before, abs(m1 - m0) / m0, abs(p1 - p0).max() / max(abs(p0).max(), 1.0)


def check_default_unchanged():
    _, dm, _, _ = run()
    _, dm_off, _, _ = run(eddington_limit=False)
    print(f"a) cap off: dM {dm!r}")
    assert np.allclose(dm, dm_off, rtol=1.0e-12, atol=0.0), "eddington_limit=False differs from the default"
    assert np.allclose(dm, REFERENCE_DM, rtol=1.0e-12, atol=0.0), "the result without the cap changed"


def check_cap():
    sim, dm_free, _, _ = run()
    _, dm, merr, perr = run(eddington_limit=True)
    m_p = constants.m_p.to(sim.mUnits).value
    sigma_T = constants.sigma_T.to(f"{sim.dUnits}2").value
    cap = DT * 4.0 * np.pi * sim.G * np.array(MASSES) * m_p / (0.1 * sigma_T * sim.c)
    print(f"b) free {dm_free!r}\n   capped {dm!r}\n   dt Mdot_Edd {cap!r}; mass error {merr:.1e}, momentum error {perr:.1e}")
    assert dm_free[0] > 2.0 * cap[0] and dm_free[1] > 2.0 * cap[1] and dm_free[2] < 0.5 * cap[2], "bad test setup"
    assert np.all(dm <= cap * (1.0 + 1.0e-10)), "a sink exceeds dt Mdot_Edd"
    assert np.allclose(dm[:2], cap[:2], rtol=1.0e-9), "the capped sinks must accrete exactly the cap (unsaturated cells)"
    assert abs(dm[2] / dm_free[2] - 1.0) < 1.0e-12, "a sink below the cap must be unchanged"
    assert merr < 1.0e-12 and perr < 1.0e-10
    _, dm_eff, _, _ = run(eddington_limit=True, eddington_efficiency=0.2)
    assert np.allclose(dm_eff[:2], 0.5 * cap[:2], rtol=1.0e-9), "the cap must scale as 1 / efficiency"


def check_invalid():
    sim, gas, sink = make(use_units=False)
    rho0 = gas.rho.copy()
    for kwargs in (dict(eddington_limit=True), ):
        try:
            sink.accrete_from_gas(gas, dt=DT, sound_speed=CS, **kwargs)
        except ValueError as exc:
            print(f"c) use_units=False with the cap: ValueError ({exc})")
        else:
            raise AssertionError("use_units=False with the cap must raise ValueError")
    assert bool(cp.all(gas.rho == rho0))
    sim, gas, sink = make()
    for kwargs in (dict(eddington_limit=True, eddington_efficiency=0.0), dict(eddington_limit=True, eddington_efficiency=-0.1),
                   dict(eddington_limit=True, eddington_efficiency=float("nan")), dict(eddington_limit="yes")):
        try:
            sink.accrete_from_gas(gas, dt=DT, sound_speed=CS, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} must raise ValueError")
    print("c) invalid efficiency / flag: ValueError")


def main():
    check_default_unchanged()
    check_cap()
    check_invalid()
    print("PASS: optional Eddington cap (off = unchanged, on = <= dt Mdot_Edd, conservation exact, invalid use rejected)")


if __name__ == "__main__":
    main()

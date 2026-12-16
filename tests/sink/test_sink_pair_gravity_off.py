"""Test: with use_gravity=False the sinks do not attract each other and no sink-sink potential energy is booked.

Two sinks (BH + reservoir with different Gaussian widths) at rest:
a) _pair_accelerations and potential_energy_analytic are exactly zero with use_gravity=False, non-zero with True,
b) after a short evolve the sinks have not moved towards each other with False (and have with True),
c) drain_reservoir books nothing in E_diss_kin_total with False (and does with True, where the pair energy changes),
d) merge_close_sinks of two sinks at rest (no kinetic energy) books dE_diss = 0 with False (non-zero with True)."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 10.0
STEPS = 5
H = 1.0e-3


def build(use_gravity, separation=3.0):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=16, total_time=STEPS * H, h=H, order_of_evolution=2,
                               use_gravity=use_gravity, use_units=True, use_sponge=False, self_int=False)
        sink = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[5.0e10, 5.0e10],
                         initial_positions=[[-separation / 2, 0.0, 0.0], [separation / 2, 0.0, 0.0]],
                         initial_velocities=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], softening_bh=0.3, softening_cusp=1.0,
                         smooth_force=True)
        sink.mass_res = cp.asarray([3.0e10, 3.0e10])
        sink.mass_bh = cp.asarray([2.0e10, 2.0e10])
        sink.masses = sink.mass_bh + sink.mass_res
        sink.reservoir_tau = 0.0
        sim.add_baryons(sink)
        sim.initialize_simulation()
    return sim, sink


def main():
    for use_gravity in (True, False):
        sim, sink = build(use_gravity)
        acc = float(cp.abs(sink._pair_accelerations()).max())
        energy = float(sink.potential_energy_analytic())
        print(f"use_gravity={use_gravity}: max|pair acceleration| = {acc:.3e}, pair energy = {energy:.3e}")
        if use_gravity:
            assert acc > 0.0 and energy != 0.0, "set-up: the pair must interact with gravity on"
        else:
            assert acc == 0.0 and energy == 0.0, "use_gravity=False: no pair acceleration and no pair energy"

        with redirect_stdout(io.StringIO()):
            sim.evolution.evolve([], save_every=STEPS, diagnostics_every=STEPS)
        speed = float(cp.abs(sink.velocities).max())
        print(f"  speed after {STEPS} steps: {speed:.3e}")
        assert (speed > 0.0) if use_gravity else (speed == 0.0), "use_gravity=False: the sinks must not attract each other"

        sim, sink = build(use_gravity)
        sink.drain_reservoir(1.0e-3)
        booked = float(sink.E_diss_kin_total)
        print(f"  drain: E_diss_kin_total = {booked:.3e}")
        assert (booked != 0.0) if use_gravity else (booked == 0.0), "drain_reservoir books pair energy only with gravity"

        sim, sink = build(use_gravity, separation=0.5)
        with redirect_stdout(io.StringIO()):
            n, dE = sink.merge_close_sinks(r_merge=2.0, bound_check=False)
        print(f"  merge: merged {n}, dE_diss = {dE:.3e}")
        assert n == 1
        assert (dE != 0.0) if use_gravity else (dE == 0.0), "merge_close_sinks books pair energy only with gravity"
    print("PASS")


if __name__ == "__main__":
    main()

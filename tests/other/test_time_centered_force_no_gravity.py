"""Check: with use_gravity=False the time-centred force path is skipped (no trial drift, no extra Poisson solve) and the
results are bitwise those of the frozen force.

Without gravity the only force on a particle or a sink is the static potential, fixed in time, so the force at the predicted
end of the step equals the force at the start. Setup of test_static_potential_baryons.py (periodic harmonic well, one
particle or one sink, a few steps).
    1) Evolution._time_centered_forces is never called with baryon_time_centered_force = True,
    2) the final positions and velocities are bitwise equal to the run with baryon_time_centered_force = False."""

from pathlib import Path
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
import io

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TESTS_OTHER = Path(__file__).resolve().parent
if str(TESTS_OTHER) not in sys.path:
    sys.path.insert(0, str(TESTS_OTHER))

import cupy as cp

import test_static_potential_baryons as base
from schronos.Classes.Simulation_Class import Simulation_Class

STEPS = 10


def run(root, make_body, centered):
    """Evolve one body in the well; returns (positions, velocities, number of calls of _time_centered_forces)."""
    previous = Simulation_Class.baryon_time_centered_force
    Simulation_Class.baryon_time_centered_force = centered
    try:
        sim = base.make_sim(root, steps=STEPS)
        body = make_body(sim)
        sim.add_baryons(body)
        calls = []
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
            original = sim.evolution._time_centered_forces
            sim.evolution._time_centered_forces = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
            sim.evolution.evolve([], save_every=STEPS, diagnostics_every=STEPS)
        return cp.asnumpy(body.positions), cp.asnumpy(body.velocities), len(calls)
    finally:
        Simulation_Class.baryon_time_centered_force = previous


def main():
    tmp = tempfile.mkdtemp(prefix="tc_no_gravity_")
    try:
        for name, make_body in (("particle", base.particle), ("sink", base.sink)):
            x_on, v_on, calls = run(tmp, make_body, True)
            x_off, v_off, _ = run(tmp, make_body, False)
            print(f"{name}: _time_centered_forces calls = {calls}, x = {x_on[0]}")
            assert calls == 0, f"{name}: the predictor must be skipped with use_gravity=False"
            assert (x_on == x_off).all() and (v_on == v_off).all(), f"{name}: results differ from the frozen force"
            assert abs(x_on[0, 0] - base.X0) > 1e-6, f"{name}: the body did not move, the test checks nothing"
        print("PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

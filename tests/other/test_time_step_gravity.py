"""Check: the time-step check includes the gravity of the initial state (max|phi_gravity + phi_static| in the potential limit).

A 1e8 Msun soliton in a 19.2 kpc box, N = 16: the grid limit on h is 0.039, with gravity 0.0097.
    1) h = 0.02 raises ValueError in initialize_simulation with use_gravity=True, passes with use_gravity=False,
    2) strict_time_step = False only warns and goes on,
    3) h = 0.005 is accepted with gravity,
    4) without any wave function (baryons only) the check is skipped: a huge h passes, with psi it raises."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def make(root, h, use_gravity):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=2 * h, h=h, use_gravity=use_gravity,
                               output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat",
                                              means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1,
                                              spin=0, desired_soliton_mass=1.0e8, random_seed=1))
    return sim


def initialize(sim):
    out = io.StringIO()
    with redirect_stdout(out):
        sim.initialize_simulation()
    return out.getvalue()


def main():
    tmp = tempfile.mkdtemp(prefix="dt_gravity_test_")
    try:
        try:
            initialize(make(tmp, 0.02, True))
        except ValueError as error:
            assert "stability limit" in str(error)
            print("raised as expected:", str(error)[:90])
        else:
            raise AssertionError("h = 0.02 is above the gravity limit and must raise")
        initialize(make(tmp, 0.02, False))                     # without gravity the same step is fine
        sim = make(tmp, 0.02, True)
        sim.strict_time_step = False
        assert "exceeds the stability criterion" in initialize(sim), "strict_time_step = False must warn and continue"
        initialize(make(tmp, 0.005, True))
        # baryons only: nothing to protect, the check is skipped
        with redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=2.0, h=1.0, output_root=tmp)
            sim.add_baryons(Baryons(simulation=sim, N_particles=1, total_mass=1.0, init_profile="uniform"))
        assert "check is skipped" in initialize(sim)
        try:
            initialize(make(tmp, 1.0, False))
        except ValueError:
            pass
        else:
            raise AssertionError("with psi the same huge h must raise")
        print("PASS: the time-step check includes the gravity of the initial state")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

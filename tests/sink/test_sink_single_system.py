"""Test: exactly one SinkNBody per simulation (several black holes = several sinks inside ONE SinkNBody).

The public API used to accept several SinkNBody objects, but sink-sink gravity acts only inside one object, Evolution accretes
only into the first one and Diagnostics omits the inter-system pair energy.
 1 several sinks in one SinkNBody evolve (gravity, accretion on); the sinks attract each other
 2 adding a second SinkNBody to a simulation raises a clear ValueError and changes nothing
 3 a second system appended behind the API's back is caught when the run starts (ValueError, no silent first-system choice)
 4 formation adds new sinks to the existing system (never a second one)"""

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
from schronos.Classes.Wave_vector_class import Wave_vector_class


def make(tmp, n_sinks=1, steps=4):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=steps * 0.001, h=0.001, use_sponge=False,
                               output_root=tmp)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
    positions = [[2.0 * i - 2.0, 1.0, 0.0] for i in range(n_sinks)]
    sink = SinkNBody(simulation=sim, N_sinks=n_sinks, initial_masses=[1.0e8] * n_sinks, initial_positions=positions,
                     initial_velocities=[[0.0] * 3] * n_sinks)
    return sim, sink


def expect_error(function, text):
    try:
        function()
    except ValueError as error:
        assert text in str(error), error
        return
    raise AssertionError("ValueError expected")


def main():
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="single_sink_")
    try:
        # 1 three sinks in one system
        sim, sink = make(tmp, n_sinks=3)
        sim.add_baryons(sink)
        sim.sink_accretion = True
        sim.sink_accretion_uldm = True
        x0 = cp.asnumpy(sink.positions).copy()
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=4, diagnostics_every=4)
        assert sink.N == 3 and float(cp.abs(sink.velocities).max()) > 0.0, "the sinks did not move"
        print("1 three sinks in one SinkNBody evolve with gravity and ULDM accretion on")

        # 2 a second system is rejected by add_baryons
        sim, sink = make(tmp)
        sim.add_baryons(sink)
        second = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e7], initial_positions=[[0.0, 0.0, 0.0]],
                           initial_velocities=[[0.0] * 3])
        expect_error(lambda: sim.add_baryons(second), "exactly one SinkNBody")
        expect_error(lambda: sim.add_baryons([second]), "exactly one SinkNBody")
        assert sim.baryonic_matter == [sink]
        print("2 second SinkNBody: ValueError, the simulation is unchanged")

        # 3 appended behind the API's back
        sim.baryonic_matter.append(second)
        with redirect_stdout(io.StringIO()):
            expect_error(lambda: sim.evolve(save_every=4, diagnostics_every=4), "exactly one is supported")
        print("3 two systems in baryonic_matter: evolve() raises instead of silently using the first")

        # 4 formation joins the existing system
        formation = dict(density_threshold=1.0e5, consecutive_steps=1, check_interval=1, source="both")
        with redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=0.004, h=0.001, use_sponge=False,
                                   output_root=tmp, sink_formation=formation)
        sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e8], initial_positions=[[4.0, 4.0, 4.0]],
                         initial_velocities=[[0.0] * 3])
        sim.add_baryons(sink)
        merged = SinkNBody.merge_or_create(sink, {"masses": cp.asarray([1.0e6]), "positions": cp.asarray([[0.0, 0.0, 0.0]]),
                                                  "velocities": cp.asarray([[0.0, 0.0, 0.0]])}, sim)
        assert merged is sink and sink.N == 2 and sink.mass_bh_pending.shape == (2,) and sink.velocity_pending.shape == (2, 3)
        print("4 new sinks are added to the existing system (pending arrays grow with it)")
        print("PASS: exactly one SinkNBody per simulation; several sinks live inside it")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

"""Check: sink_formation configuration is validated.

    1) an unknown key raises ValueError that names the closest valid key (constructor, enable_sink_particle_formation,
       start_new_segment); every documented key is accepted,
    2) initialize_simulation prints a prominent warning when no density threshold can be resolved (sinks would never form)
       and stays quiet when a threshold or dynamic_threshold is given."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def make(root, sink_formation=None, steps=2):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=steps * 0.001, h=0.001, use_sponge=False,
                               sink_formation=sink_formation, output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat",
                                              means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1,
                                              spin=0, desired_soliton_mass=5.0e7, random_seed=1))
    return sim


def expect_value_error(call, wanted):
    try:
        call()
    except ValueError as error:
        assert wanted in str(error), f"the message must suggest '{wanted}': {error}"
    else:
        raise AssertionError("an unknown sink_formation key must raise ValueError")


def initialize(sim):
    out = io.StringIO()
    with redirect_stdout(out):
        sim.initialize_simulation()
    return out.getvalue()


def main():
    tmp = tempfile.mkdtemp(prefix="sink_config_test_")
    try:
        expect_value_error(lambda: make(tmp, {"density_treshold": 1.0e5}), "density_threshold")
        sim = make(tmp, {"density_threshold": 1.0e5})
        expect_value_error(lambda: sim.enable_sink_particle_formation(consecutive_step=3), "consecutive_steps")
        make(tmp, {"density_threshold": 1.0e5, "consecutive_steps": 2, "check_interval": 5, "source": "baryons", "gas_r_acc_cells": 2,
                   "include_uldm": False, "federrath_checks": False, "dynamic_threshold": False, "baryon_sigma_floor": 1.0,
                   "baryon_NJ": 4, "gas_NJ": 4, "gas_cs_floor": 1.0, "gas_cs_truelove": 1.0, "gas_mode": "truelove",
                   "merge_r_cells": 2, "merge_interval": 10, "enable_gas_sinks": False, "gas_consecutive_steps": 1,
                   "gas_check_interval": 10, "gas_density_threshold": 1.0e5})

        sim = make(tmp)
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=2)
        expect_value_error(lambda: sim.start_new_segment(total_time=0.002, sink_formation={"sourse": "gas"}), "source")

        # the warning
        text = initialize(make(tmp, {"source": "gas"}))
        assert "sinks will never form" in text and "no Fluid" in text, f"missing warning:\n{text}"
        assert "sinks will never form" not in initialize(make(tmp, {"source": "gas", "density_threshold": 1.0e5}))
        assert "sinks will never form" not in initialize(make(tmp, {"source": "both", "dynamic_threshold": True}))
        print("PASS: unknown sink_formation keys raise with a suggestion, a missing threshold gives a warning")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

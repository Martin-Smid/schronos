"""Check: validation and end time of Simulation_Class.

    1) dim, N, h and total_time must be positive (ValueError; NaN is rejected too),
    2) a boundary that is not a number raises BoundaryFormatError (dx and dV are computed only after the validation),
    3) an unknown unit name raises ValueError at once (sim_units are parsed with astropy.units.Unit),
    4) after a run whose total_time is not a multiple of h, sim.current_time is the real end time num_steps * h."""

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
from schronos.Errors.Errors import BoundaryFormatError

UNITS = {"dUnits": "kpc", "tUnits": "Gyr", "mUnits": "Msun", "eUnits": "eV"}


def make(**changes):
    args = dict(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=0.01, h=0.001, use_sponge=False)
    args.update(changes)
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(**args)


def expect(error, call, wanted=""):
    try:
        call()
    except error as raised:
        assert wanted in str(raised), f"message must contain '{wanted}': {raised}"
    else:
        raise AssertionError(f"{error.__name__} expected")


def main():
    for name, value in (("N", 0), ("N", -4), ("h", 0.0), ("h", -1.0), ("h", float("nan")), ("total_time", 0.0), ("total_time", -1.0)):
        expect(ValueError, lambda: make(**{name: value}), "positive")
    expect(ValueError, lambda: make(dim=0, boundaries=[]), "positive")

    expect(BoundaryFormatError, lambda: make(boundaries=[("a", "b")] * 3))
    expect(BoundaryFormatError, lambda: make(boundaries=[(1.0, -1.0)] * 3))

    expect(ValueError, lambda: make(sim_units=dict(UNITS, eUnits="notaunit")), "notaunit")
    expect(ValueError, lambda: make(sim_units=dict(UNITS, mUnits="notaunit")), "notaunit")

    tmp = tempfile.mkdtemp(prefix="sim_validation_test_")
    try:
        sim = make(total_time=0.0035, h=0.001, output_root=tmp)             # 3.5 steps: runs 3, ends at t = 0.003
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=3)
        assert sim.num_steps == 3 and sim.current_time == sim.num_steps * sim.h, f"current_time {sim.current_time}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: positive dim, N, h, total_time; boundaries validated before use; unit names parsed; current_time is the real end")


if __name__ == "__main__":
    main()

"""Check: i-SPin (self_int_model=2) is refused for the spherical-basis fields of a Wave_vector_class with spin >= 1.

The kick uses the invariant s = psi.psi = sum_j psi_j^2 (no complex conjugate), valid for Cartesian components. Wave_vector_class
evolves amplitudes psi_m in the complex basis e_m of spin_one_basis (psi_m = e_m^dagger v for a Cartesian vector v), where the
invariant is v.v = psi_0^2 - 2 psi_+ psi_-, not sum_m psi_m^2.
    1) the numbers: for random v, sum_m psi_m^2 != v.v while psi_0^2 - 2 psi_+ psi_- = v.v (the basis in the code),
    2) initialize_simulation raises UnsupportedCombinationError for ispin + Wave_vector_class(spin=1),
    3) the same fields without ispin, a scalar (spin 0) field with ispin and separate Cartesian Wave_function objects with ispin
       are accepted."""
import io
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Errors.Errors import UnsupportedCombinationError


def make_sim(tmp, model):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(
            dim=3,
            boundaries=[(-5.0, 5.0)] * 3,
            N=16,
            total_time=0.002,
            h=0.001,
            use_sponge=False,
            output_root=str(tmp),
            self_int_model=model,
            self_int_lambda=1e-100 if model == "ispin" else 0.0,
        )


def vector(sim, spin):
    return Wave_vector_class(
        simulation=sim,
        spin=spin,
        packet_type="gaussian",
        means=[0, 0, 0],
        st_deviations=[1.0] * 3,
        momenta=[0, 0, 0],
        mass=1,
        omega=1,
    )


def main():
    rng = np.random.default_rng(3)
    basis = Wave_vector_class.spin_one_basis()
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = {m: np.vdot(basis[m], v) for m in (-1, 0, 1)}
    cartesian = v @ v
    assert abs(sum(p * p for p in psi.values()) - cartesian) > 1e-3, "sum psi_m^2 must differ from v.v"
    assert abs(psi[0] ** 2 - 2 * psi[1] * psi[-1] - cartesian) < 1e-12, "spherical invariant is psi_0^2 - 2 psi_+ psi_-"

    tmp = tempfile.mkdtemp(prefix="ispin_guard_")
    try:
        sim = make_sim(tmp, "ispin")
        with redirect_stdout(io.StringIO()):
            sim.add_wave_vector(vector(sim, 1))
        try:
            with redirect_stdout(io.StringIO()):
                sim.initialize_simulation()
        except UnsupportedCombinationError as error:
            assert "spherical basis" in str(error)
        else:
            raise AssertionError("ispin with a spin-1 Wave_vector_class must raise UnsupportedCombinationError")

        sim = make_sim(tmp, "none")
        with redirect_stdout(io.StringIO()):
            sim.add_wave_vector(vector(sim, 1))
            sim.initialize_simulation()

        sim = make_sim(tmp, "ispin")
        with redirect_stdout(io.StringIO()):
            sim.add_wave_vector(vector(sim, 0))
            sim.initialize_simulation()

        sim = make_sim(tmp, "ispin")
        with redirect_stdout(io.StringIO()):
            components = [vector(sim, 0).wave_vector[0] for _ in range(3)]
            sim.add_wave_vector(components)
            sim.initialize_simulation()
        print("PASS: i-SPin refused for spherical-basis spin >= 1 fields; spin 0 and separate Cartesian wave functions accepted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

"""Check: input handling of Simulation_Class.

1) parameter_check raises (MissingArgumentError / TypeMismatchError) instead of printing and calling sys.exit(0),
2) m_s, sponge_V0 and self_int_g / self_int_lambda / self_int_g5 accept int and NumPy numbers and are stored as float,
3) num_steps rounds total_time / h when it is an integer within 1e-10 (0.3 / 0.1 -> 3), is the same in the wave functions,
   and a total_time that is not a multiple of h still truncates but warns,
4) use_sponge is off by default,
4b) use_sponge / sponge_V0 can be changed on an existing object,
5) sim.grids are CuPy arrays and packet_type="gaussian" works,
6) evolve() without save_every saves about 5 snapshots."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import sys
import warnings

import cupy as cp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Errors.Errors import MissingArgumentError, TypeMismatchError


def make(**kwargs):
    args = dict(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=0.01, h=0.001)
    args.update(kwargs)
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(**args)


def main():
    # 1) errors are exceptions, not SystemExit
    try:
        make(N=16.0)
    except TypeMismatchError as error:
        assert "Expected 'int' for argument 'N'" in str(error)
    else:
        raise AssertionError("a wrong type must raise TypeMismatchError")
    try:
        with redirect_stdout(io.StringIO()):
            Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=0.01)
    except MissingArgumentError as error:
        assert "'h' is required" in str(error)
    else:
        raise AssertionError("a missing argument must raise MissingArgumentError")

    # 2) int / NumPy numbers for m_s, sponge_V0, a_s
    sim = make(m_s=3, sponge_V0=1, self_int_g=-1, self_int_lambda=2, self_int_g5=1, use_sponge=True)
    assert isinstance(sim.m_s, float) and isinstance(sim.sponge_V0, float) and isinstance(sim.self_int_g, float)
    assert isinstance(sim.self_int_lambda, float) and isinstance(sim.self_int_g5, float)
    sim = make(m_s=np.float32(2.5e-22), sponge_V0=np.int64(1), self_int_g=np.float32(-1e-80))
    assert isinstance(sim.m_s, float) and isinstance(sim.sponge_V0, float) and isinstance(sim.self_int_g, float)

    # 3) number of steps
    sim = make(total_time=0.3, h=0.1)
    assert sim.num_steps == 3, f"0.3 / 0.1 must give 3 steps, got {sim.num_steps}"
    wave = Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[1.0] * 3,
                             momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=1.0e6)
    assert wave.wave_vector[0].num_steps == sim.num_steps, "wave.num_steps must equal sim.num_steps"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = make(total_time=0.35, h=0.1)
    assert sim.num_steps == 3 and any("multiple" in str(w.message) for w in caught), "a non-multiple must warn and truncate"

    # 4) the sponge is off by default
    assert make().use_sponge is False and make().sponge_potential is None

    # 4b) use_sponge / sponge_V0 are properties: assigning on an existing object rebuilds the sponge potential
    sim = make()
    sim.use_sponge = True
    assert sim.sponge_potential is not None, "use_sponge = True on an existing object must build the sponge"
    first = cp.asnumpy(cp.imag(sim.sponge_potential)).copy()
    sim.sponge_V0 = 1
    assert isinstance(sim.sponge_V0, float)
    assert np.allclose(cp.asnumpy(cp.imag(sim.sponge_potential)), first * (1.0 / 0.6), rtol=1e-5), "sponge_V0 must rescale the sponge"
    sim.use_sponge = False
    assert sim.sponge_potential is None

    # 5) CuPy grids and the gaussian packet
    sim = make()
    assert all(isinstance(g, cp.ndarray) for g in sim.grids), "sim.grids must be CuPy arrays"
    ref = np.linspace(-5.0, 5.0, 16, endpoint=False)
    assert np.array_equal(cp.asnumpy(sim.grids[0])[:, 0, 0], ref), "grid values must be the np.linspace values"
    wave = Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[1.0] * 3,
                             momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=1.0e6)
    psi = cp.asnumpy(wave.wave_vector[0].psi)
    assert psi.shape == (16,) * 3 and np.isfinite(psi).all() and abs(psi).max() > 0
    # 6) evolve() without save_every saves about 5 snapshots (max(1, num_steps // 5)), an explicit value is kept
    import shutil, tempfile
    tmp = tempfile.mkdtemp(prefix="sim_inputs_test_")
    try:
        sim = make(boundaries=[(-9.6, 9.6)] * 3, total_time=0.01, h=0.001, output_root=tmp)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        with redirect_stdout(io.StringIO()):
            sim.evolve()
        assert len(sim.accessible_times) == 6, f"default save_every must give 6 saved times, got {sim.accessible_times}"
        with redirect_stdout(io.StringIO()):
            sim = make(boundaries=[(-9.6, 9.6)] * 3, total_time=0.004, h=0.001, output_root=tmp)
            sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat",
                                                  means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1,
                                                  spin=0, desired_soliton_mass=5.0e7, random_seed=1))
            sim.evolve(save_every=1)
        assert len(sim.accessible_times) == 5, "save_every=1 must still save every step"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("PASS: parameter_check raises, int/NumPy inputs, num_steps rounding, sponge off by default, CuPy grids, gaussian packet")


if __name__ == "__main__":
    main()

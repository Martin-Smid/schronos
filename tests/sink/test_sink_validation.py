"""Test: input validation, array ownership and irreversible-process guards of SinkNBody.

 1 constructor: shapes, finite / positive values, softening, capture radius, reservoir time; valid inputs keep working
 2 the sink owns its arrays (changing the caller's arrays afterwards does not move the sink); add_new_sink validates first
 3 drain_reservoir: -expm1(-dt / tau), zero dt is a no-op (also for tau = 0), tau = 0 drains all for dt > 0, mass is conserved,
   negative / non-finite dt raise without changing the state; the same for the other irreversible processes
 4 an object restored from a checkpoint (built without __init__) still works with the new class-level options
 5 which configurations use reservoir_tau = 10 and which None (= 10 h) is reported by the defaults below"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX, N = 8.0, 16


def make_sim():
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def expect_error(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def check_constructor():
    sim = make_sim()
    good = dict(simulation=sim, N_sinks=2, initial_masses=[1.0e8, 2.0e8], initial_positions=[[0, 0, 0], [1, 1, 1]],
                initial_velocities=[[0, 0, 0], [0, 1, 0]])
    SinkNBody(**good)
    SinkNBody(**{**good, "initial_masses": np.array([1.0e8, 2.0e8]), "initial_positions": cp.zeros((2, 3))})          # numpy / cupy
    SinkNBody(**good, reservoir_tau=0.0)
    assert SinkNBody(**good, reservoir_tau=None).reservoir_tau == 10.0 * sim.h
    assert SinkNBody(**good).reservoir_tau == 10.0
    bad = {
        "mass shape": dict(initial_masses=[1.0e8]),
        "mass zero": dict(initial_masses=[1.0e8, 0.0]),
        "mass negative": dict(initial_masses=[1.0e8, -1.0]),
        "mass nan": dict(initial_masses=[1.0e8, float("nan")]),
        "mass inf": dict(initial_masses=[1.0e8, float("inf")]),
        "mass text": dict(initial_masses=["a", "b"]),
        "position shape": dict(initial_positions=[[0, 0], [1, 1]]),
        "position nan": dict(initial_positions=[[0, 0, 0], [1, float("nan"), 1]]),
        "velocity shape": dict(initial_velocities=[[0, 0, 0]]),
        "velocity inf": dict(initial_velocities=[[0, 0, 0], [0, float("inf"), 0]]),
        "softening_bh 0": dict(softening_bh=0.0),
        "softening_bh neg": dict(softening_bh=-1.0),
        "softening_bh nan": dict(softening_bh=float("nan")),
        "softening_cusp 0": dict(softening_cusp=0.0),
        "softening_length neg": dict(softening_length=-0.1),
        "capture 0": dict(capture_radius=0.0),
        "capture nan": dict(capture_radius=float("nan")),
        "tau negative": dict(reservoir_tau=-1.0),
        "tau nan": dict(reservoir_tau=float("nan")),
        "tau inf": dict(reservoir_tau=float("inf")),
        "N_sinks 0": dict(N_sinks=0),
    }
    for label, change in bad.items():
        try:
            SinkNBody(**{**good, **change})
        except ValueError:
            continue
        raise AssertionError(f"{label}: ValueError expected")
    print(f"1 constructor: {len(bad)} invalid inputs rejected, valid numpy / cupy / list inputs and tau = 0 / None / 10 accepted")


def check_ownership_and_add():
    sim = make_sim()
    masses, positions, velocities = np.array([1.0e8]), np.array([[1.0, 2.0, 3.0]]), np.array([[0.1, 0.2, 0.3]])
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=masses, initial_positions=positions, initial_velocities=velocities)
    masses[0], positions[0, 0], velocities[0, 1] = 5.0, 99.0, 99.0
    assert float(sink.mass_bh[0]) == 1.0e8 and float(sink.positions[0, 0]) == 1.0 and float(sink.velocities[0, 1]) == 0.2
    gpu_masses = cp.asarray([1.0e8])
    gpu_positions = cp.asarray([[1.0, 2.0, 3.0]])
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=gpu_masses, initial_positions=gpu_positions,
                     initial_velocities=cp.zeros((1, 3)))
    gpu_masses[0] = 1.0
    gpu_positions[0, 0] = -7.0
    sink.mass_res[0] += 5.0
    assert float(sink.mass_bh[0]) == 1.0e8 and float(sink.positions[0, 0]) == 1.0, "the sink aliases the caller's CuPy arrays"
    # add_new_sink: validated before any change, inputs copied
    n = sink.N
    for kwargs in (dict(mass=-1.0, position=[0, 0, 0], velocity=[0, 0, 0]), dict(mass=1.0, position=[0, 0], velocity=[0, 0, 0]),
                   dict(mass=1.0, position=[0, 0, float("nan")], velocity=[0, 0, 0]), dict(mass=float("inf"), position=[0, 0, 0],
                                                                                       velocity=[0, 0, 0]),
                   dict(mass=1.0, position=[0, 0, 0], velocity=[0, 0, 0, 0])):
        expect_error(lambda: sink.add_new_sink(**kwargs))
        assert sink.N == n and sink.positions.shape == (n, 3) and sink.mass_bh.shape == (n,) and sink.mass_res.shape == (n,)
    p = np.array([2.0, 2.0, 2.0])
    sink.add_new_sink(mass=3.0e7, position=p, velocity=np.zeros(3))
    p[0] = 50.0
    assert sink.N == n + 1 and float(sink.positions[-1, 0]) == 2.0 and float(sink.masses[-1]) == 3.0e7
    print("2 arrays are copied (NumPy and CuPy inputs); add_new_sink validates before changing anything")


def check_drain_and_dt():
    sim = make_sim()
    sink = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[1.0e8, 2.0e8], initial_positions=[[0, 0, 0], [1, 1, 1]],
                     initial_velocities=[[0.0] * 3] * 2, reservoir_tau=0.5)
    sink.mass_res = cp.asarray([4.0e7, 1.0e7])
    sink.masses = sink.mass_bh + sink.mass_res
    total = float(sink.masses.sum())
    for dt in (1.0e-12, 1.0e-3, 0.5, 40.0):
        s = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0], initial_positions=[[0, 0, 0]],
                      initial_velocities=[[0.0] * 3], reservoir_tau=0.5)
        s.mass_res = cp.asarray([1.0])
        s.masses = s.mass_bh + s.mass_res
        s.drain_reservoir(dt)
        assert abs(float(s.mass_res[0]) - np.exp(-dt / 0.5)) < 2.0e-16, f"dt = {dt}"
        assert abs(float(s.mass_bh[0] + s.mass_res[0]) - 2.0) < 4.0e-16 and float(s.masses[0]) == float(s.mass_bh[0] + s.mass_res[0])
    # tiny dt resolved by expm1 (1 - exp(-x) would lose half of the digits)
    s = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0], initial_positions=[[0, 0, 0]], initial_velocities=[[0.0] * 3],
                  reservoir_tau=1.0e3)
    s.mass_res = cp.asarray([1.0])
    s.drain_reservoir(1.0e-9)
    assert abs(float(s.mass_res[0]) - (1.0 + np.expm1(-1.0e-12))) < 1.0e-16
    # zero dt, tau = 0, negative and non-finite dt
    sink.reservoir_tau = 0.0
    snapshot = (sink.mass_bh.copy(), sink.mass_res.copy())
    sink.drain_reservoir(0.0)
    assert bool((sink.mass_bh == snapshot[0]).all()) and bool((sink.mass_res == snapshot[1]).all()), "dt = 0 drained (tau = 0)"
    for bad in (-1.0e-3, float("nan"), float("inf")):
        expect_error(lambda: sink.drain_reservoir(bad))
    assert bool((sink.mass_bh == snapshot[0]).all()) and bool((sink.mass_res == snapshot[1]).all())
    sink.drain_reservoir(1.0e-9)
    assert float(sink.mass_res.max()) == 0.0 and abs(float(sink.masses.sum()) - total) < 1.0e-6, "tau = 0 must drain everything"
    # the other irreversible processes reject a bad dt before touching anything
    class Dummy:
        pass
    for bad in (-1.0, float("nan")):
        expect_error(lambda: sink.accrete_from_uldm([Dummy()], bad))
    print("3 drain_reservoir uses -expm1(-dt / tau); dt = 0 is a no-op (also tau = 0), tau = 0 drains all for dt > 0; "
          "negative / NaN / inf dt raise without a change")


def check_restored_object():
    """what checkpointing._restore_component does: SinkNBody.__new__ and plain attributes, no __init__"""
    sim = make_sim()
    original = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[1.0e8, 2.0e8], initial_positions=[[0.3, 0.2, 0.1], [2.3, 1.2, 0.1]],
                         initial_velocities=[[0.0] * 3] * 2, softening_bh=0.4, softening_cusp=0.9)
    restored = SinkNBody.__new__(SinkNBody)
    restored.simulation, restored.N = sim, 2
    restored.positions, restored.velocities = original.positions.copy(), original.velocities.copy()
    restored.mass_bh, restored.mass_res, restored.masses = original.mass_bh.copy(), cp.asarray([1.0e7, 0.0]), original.masses.copy()
    restored.masses = restored.mass_bh + restored.mass_res
    restored.m_particle, restored.name, restored._density_cache, restored._density_cache_valid = 1.0, "sinks", None, False
    for name in ("capture_radius", "softening_length", "softening_bh", "softening_cusp", "reservoir_tau", "E_diss_formation_total",
                 "E_diss_kin_total", "E_diss_kin_last", "E_diss_merge_total", "total_accreted_mass", "accretion_history"):
        setattr(restored, name, getattr(original, name))
    restored.smooth_force = True
    zero = tuple(cp.zeros((N,) * 3) for _ in range(3))
    restored.drift(1.0e-3, zero)                                           # smoothing with a reservoir, class defaults
    restored.drain_reservoir(1.0e-3)
    restored.potential_energy_analytic()
    restored._pair_accelerations()
    assert restored.merge_close_sinks(r_merge=0.5) == (0, 0.0)
    assert restored.uldm_model == "area" and restored.uldm_kernel_sigma is None and restored.uldm_to_reservoir is False
    print("4 an object restored without __init__ (older checkpoint) works with the class-level defaults of the new options")


def main():
    check_constructor()
    check_ownership_and_add()
    check_drain_and_dt()
    check_restored_object()
    print("PASS: sink validation, ownership and irreversible-process guards")


if __name__ == "__main__":
    main()

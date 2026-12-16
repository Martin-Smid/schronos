"""Test: robustness fixes in Scribe_Class and Diagnostics_Class.

Checks
    1) Scribe attributes energy_path, trajectory_path, max_locations_path, rotation_curve_path exist (None) before setup_directories,
    2) save_run_config survives a PermissionError on the first 2 os.replace calls (Windows file lock),
    3) a corrupt run_config.json is renamed to run_config.json.corrupt-<id>, not silently dropped; a warning is printed,
    4) dead state is gone: Scribe.total_density, Scribe.max_location_log, argument h of save_final_state,
    5) _compute_potential_energy without sinks does not evaluate the sink potential, never re-evaluates static_potential
       (Evolution holds the field) and the result is bitwise the old formula (also with a smooth_force sink),
    6) a failed write of energy.csv / rotational_velocity.dat is counted in scribe.write_errors, the run continues."""

from contextlib import redirect_stdout
from pathlib import Path
import inspect
import io
import json
import os
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Scribe_Class import Scribe
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

H = 1.0e-3


def well(sim):
    x, y, z = sim.grids
    return 0.5 * sum(1.0 - cp.cos(2 * np.pi * g / 19.2) for g in (x, y, z))


def build(root, sink=None, static=None):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=4 * H, h=H, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, m_s=2.5e-22,
                               output_root=root, static_potential=static)
        sim.add_wave_vector(Wave_vector_class(packet_type="schronos/solitons/GroundState(1).dat", means=[1.0, 0, 0],
                                              st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[5.0, 0, 0],
                                              spin=0, desired_soliton_mass=5e7))
        if sink is not None:
            sim.add_baryons(SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1e6], initial_positions=[[-2.0, 0, 0]],
                                      initial_velocities=[[0, 0, 0]], smooth_force=sink))
        sim.initialize_simulation()
    return sim


def reference_potential_energy(diag, rho_w):
    """The formula of Diagnostics._compute_potential_energy before the fixes (all grids always computed)."""
    sim = diag.simulation
    dV = float(sim.dV)
    phi_w = diag.propagator.compute_gravity_potential(rho_w, use_external=False)
    phi_s = diag.sink_potential()
    rho_s = cp.zeros_like(rho_w)
    sinks = [s for s in (sim.baryonic_matter or []) if diag._is_sink_system(s)]
    for s in sinks:
        rho_s += s.deposit_to_grid_smoothed() if getattr(s, "smooth_force", False) else s.deposit_to_grid()
    W_w_self = 0.5 * cp.sum(rho_w * phi_w) * dV
    W_s_self = 0.5 * cp.sum(rho_s * phi_s) * dV
    if sinks and (diag.analytic_sink_energy or any(getattr(s, "smooth_force", False) for s in sinks)):
        W_s_self = sum(s.potential_energy_analytic() for s in sinks)
    W_cross = 0.5 * (cp.sum(rho_w * phi_s) + cp.sum(rho_s * phi_w)) * dV
    W_static = 0.0
    if sim.static_potential is not None:
        W_static = cp.sum((rho_w + rho_s) * cp.real(sim.static_potential(sim))) * dV
    return (cp.real(W_w_self + W_s_self + W_cross), cp.real(W_static), cp.real(W_w_self + W_s_self + W_cross + W_static))


def main():
    tmp = tempfile.mkdtemp(prefix="scribe_diag_test_")
    try:
        # 1) attributes before setup_directories
        scribe = Scribe(build(tmp))
        for name in ("energy_path", "trajectory_path", "max_locations_path", "rotation_curve_path"):
            assert getattr(scribe, name) is None, f"Scribe.{name} must exist and be None before setup_directories"

        # 4) dead state
        assert not hasattr(scribe, "total_density") and not hasattr(scribe, "max_location_log"), "dead Scribe attributes are back"
        assert list(inspect.signature(Scribe.save_final_state).parameters)[:6] == [
            "self", "wave_functions", "num_steps", "save_every", "h", "total_time"], "save_final_state lost the old positional order"

        sim = build(tmp)
        scribe = sim.evolution.scribe
        scribe.setup_directories(1)
        config = Path(scribe.snapshot_directory) / "run_config.json"

        # 4b) old positional call (..., save_every, h, total_time, total_density=...) gives the same files as the new keyword call
        old = scribe.save_final_state(sim.wave_functions, 3, 2, H, 0.003, total_density=None)
        new = scribe.save_final_state(sim.wave_functions, 3, 2, total_time=0.003, total_density=None)
        assert old == new and old, f"old positional call differs: {old} vs {new}"
        try:
            scribe.save_final_state(sim.wave_functions, 3, 2)
            raise AssertionError("total_time=None must raise ValueError")
        except ValueError:
            pass

        # 2) PermissionError on the first two os.replace calls
        real_replace, calls = os.replace, []

        def flaky(source, target):
            calls.append(1)
            if len(calls) <= 2:
                raise PermissionError("locked")
            return real_replace(source, target)

        os.replace = flaky
        try:
            scribe.save_run_config("running", 0)
        finally:
            os.replace = real_replace
        assert len(calls) == 3 and json.loads(config.read_text(encoding="utf-8"))["lifecycle"], "run_config.json not written after retries"

        # 3) corrupt run_config.json
        config.write_text("{ this is not json", encoding="utf-8")
        log = io.StringIO()
        with redirect_stdout(log):
            scribe.save_run_config("running", 1)
        kept = list(config.parent.glob("run_config.json.corrupt-*"))
        assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{ this is not json", "corrupt run_config.json was not kept"
        assert json.loads(config.read_text(encoding="utf-8"))["lifecycle"] and "corrupt" in log.getvalue().lower(), "no fresh file / warning"

        # 5) potential energy: bitwise old formula, no needless evaluations
        for label, kw in (("no sink", {}), ("no sink + static", {"static": well}), ("smooth sink + static", {"sink": True, "static": well}),
                          ("point sink", {"sink": False})):
            n_sink_pot, n_static = [0], [0]
            if kw.get("static") is not None:
                original_static = kw["static"]
                kw = dict(kw, static=lambda sim: (n_static.__setitem__(0, n_static[0] + 1), original_static(sim))[1])
            s = build(tmp, **kw)
            diag, evo = s.evolution.diagnostics, s.evolution
            n_static[0] = 0                                                   # Evolution evaluated the field once, in its __init__
            rho = evo._compute_total_density(s.wave_functions)
            ref = reference_potential_energy(diag, rho)
            n_static[0] = 0                                                   # the reference calls the function itself
            sink_potential = diag.sink_potential
            diag.sink_potential = lambda: (n_sink_pot.__setitem__(0, n_sink_pot[0] + 1), sink_potential())[1]
            new = diag._compute_potential_energy(s.wave_functions, rho)
            for a, b, what in zip(ref, new, ("W_self", "W_static", "W")):
                assert float(a) == float(b), f"{label}: {what} differs from the old formula: {float(a)!r} vs {float(b)!r}"
            if "sink" not in kw:
                assert n_sink_pot[0] == 0, f"{label}: the sink potential is evaluated without any sink"
            assert n_static[0] == 0, f"{label}: static_potential re-evaluated ({n_static[0]}x), Evolution holds the field"

        # 5b) static_potential replaced after initialize_simulation(): W_static follows the new function
        s = build(tmp, static=well)
        diag, evo = s.evolution.diagnostics, s.evolution
        rho = evo._compute_total_density(s.wave_functions)
        s.static_potential = lambda sim: 2.0 * well(sim) + 1.0
        direct = cp.sum(rho * cp.real(s.static_potential(s))) * float(s.dV)
        got = diag._compute_potential_energy(s.wave_functions, rho)[1]
        assert float(got) == float(cp.real(direct)), f"W_static uses a stale static_potential field: {float(got)!r} vs {float(direct)!r}"

        # 6) write errors are counted
        s = build(tmp)
        scribe = s.evolution.scribe
        scribe.setup_directories(1)
        scribe.energy_path = scribe.snapshot_directory                       # a directory: open(..., "a") fails
        scribe.rotation_curve_path = scribe.snapshot_directory
        with redirect_stdout(io.StringIO()):
            scribe.log_energy_detailed(0.0, 1.0, -1.0, 0.0, 0.5, 0.5, 0.0, -1.0, 0.0)
            scribe.save_rotation_curve(0.0, "gas", np.array([1.0]), np.array([1.0]), np.array([0.1]), np.array([1.0]))
        assert scribe.write_errors == 2, f"write_errors = {scribe.write_errors}, expected 2"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: Scribe/Diagnostics fixes (attributes, os.replace retry, corrupt config kept, no dead state, W bitwise, write errors counted)")


if __name__ == "__main__":
    main()

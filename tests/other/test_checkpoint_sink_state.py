"""Test: the state of a SinkNBody survives a checkpoint (review finding: settings were read from / written to the CLASS, so an instance
configured with uldm_model="hui" came back as "area"; pending counts of the formation tracker were lost).

 1 per-instance settings: uldm_model "hui", custom cross-section scale, minimum speed, kernel width, uldm_to_reservoir, bondi_local;
   they are restored ON THE INSTANCE and the SinkNBody class defaults are never modified
 2 pending (compensated) mass / velocity accumulators, absorption counters and the last report survive exactly
 3 the formation tracker (pending threshold counts) survives and is used by the resumed run
 4 an older checkpoint: without the ULDM absorption it loads (class-level settings go to the instance); with it it is REJECTED with a
   migration message unless accept_legacy_uldm_model=True (then the current model is used, the physics is not reproduced)
 5 two independent simulations with different sink settings in one process do not influence each other
 6 uninterrupted run == run resumed from its mid-run checkpoint (psi, sink positions, velocities, masses, pending, counters)
 7 invalid configurations are rejected: two SinkNBody components in a manifest, in a simulation"""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import shutil
import sys
import tempfile
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

M_BH = 1.0e9
H = 0.001


def build(tmp, steps=8, uldm=True, formation=None, pending=False, **settings):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=steps * H, h=H, use_sponge=False, output_root=tmp,
                               sink_formation=formation)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M_BH], initial_positions=[[1.0, 0.5, -0.5]],
                         initial_velocities=[[0.0, 0.0, 0.0]])
        sim.add_baryons(sink)
    sim.sink_accretion = uldm
    sim.sink_accretion_uldm = uldm
    k0 = 16.0 * np.pi * sim.G ** 2 * M_BH ** 2 / sim.c ** 3
    w_peak = (2.0 * np.pi * float(sink.softening_bh) ** 2) ** -1.5
    sink.uldm_cross_section_scale = 1.0e-3 / (k0 * w_peak * H)             # optical depth ~1e-3 per step (artificial, a test)
    for name, value in settings.items():
        setattr(sink, name, value)
    if pending:
        sink.mass_bh_pending = cp.asarray([3.0e-8])
        sink.mass_res_pending = cp.asarray([-1.0e-9])
        sink.velocity_pending = cp.asarray([[1.0e-17, 0.0, -2.0e-17]])
    return sim, sink


def run(sim):
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.evolve(save_every=4, diagnostics_every=4)
    return Path(sim.snapshot_directory)


def load(path, **kwargs):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class.from_checkpoint(str(path), **kwargs)


def sink_of(sim):
    return next(b for b in sim.baryonic_matter if isinstance(b, SinkNBody))


def checkpoint(run_dir, step):
    return run_dir / "checkpoints" / f"step_{step:08d}" / "manifest.json"


def expect_error(function, text=None):
    try:
        function()
    except ValueError as error:
        assert text is None or text in str(error), f"unexpected message: {error}"
        return str(error)
    raise AssertionError("ValueError expected")


def main():
    class_defaults = {name: getattr(SinkNBody, name) for name in SinkNBody.INSTANCE_SETTINGS}
    tmp = tempfile.mkdtemp(prefix="sink_ckpt_")
    try:
        # 1 + 2: settings, pending accumulators, counters
        custom = dict(uldm_model="hui", uldm_min_speed=0.7, uldm_kernel_sigma=0.83, uldm_to_reservoir=True, bondi_local=True)
        sim, sink = build(tmp, steps=4, pending=True, **custom)
        scale = sink.uldm_cross_section_scale
        run_dir = run(sim)
        final = sink_of(sim)
        loaded = sink_of(load(run_dir))
        for name, value in dict(custom, uldm_cross_section_scale=scale).items():
            assert getattr(loaded, name) == value, f"{name}: {getattr(loaded, name)!r} != {value!r}"
            assert name in loaded.__dict__
        assert all(getattr(SinkNBody, n) == v for n, v in class_defaults.items()), "the restore modified the SinkNBody class"
        for name in ("mass_bh", "mass_res", "mass_bh_pending", "mass_res_pending", "velocity_pending", "velocities", "positions"):
            assert np.array_equal(cp.asnumpy(getattr(loaded, name)), cp.asnumpy(getattr(final, name))), f"{name} not restored exactly"
        for name in ("uldm_regularized_count", "E_diss_uldm_total", "total_accreted_mass"):
            assert getattr(loaded, name) == getattr(final, name), name
        assert loaded.uldm_last_report == json.loads(json.dumps(final.uldm_last_report)) and final.uldm_last_report is not None
        assert float(final.mass_res[0]) > 0.0, "the run absorbed nothing: the test would prove little"
        print(f"1 per-instance settings restored on the instance (hui, scale {scale:.3g}, min speed 0.7, sigma 0.83, to reservoir, "
              f"bondi_local); class defaults untouched")
        print(f"2 pending mass {float(loaded.mass_bh_pending[0]):.1e} / {float(loaded.mass_res_pending[0]):.1e}, velocity {cp.asnumpy(loaded.velocity_pending)[0]}, "
              f"counters and last report restored exactly")

        # 3 formation tracker: counters accumulate (never reach the required count), checkpoint, resume
        formation = dict(density_threshold=1.0e5, consecutive_steps=1000, check_interval=1, source="both", include_uldm=True)   # the ULDM density drives the counters (the default is False)
        sim, sink = build(tmp, steps=4, uldm=False, formation=formation)
        run_dir = run(sim)
        saved = cp.asnumpy(sim.evolution.sink_tracker.threshold_counter)
        assert saved.max() == 4, f"the tracker should have counted 4 steps, got {saved.max()}"
        stored = np.load(checkpoint(run_dir, 4).parent / "sink_tracker.npy")
        assert np.array_equal(stored, saved), "checkpoint does not hold the tracker counters"
        resumed = load(run_dir)
        with redirect_stdout(io.StringIO()):
            resumed.initialize_simulation()
        assert np.array_equal(cp.asnumpy(resumed.evolution.sink_tracker.threshold_counter), saved), "tracker counters lost on restart"
        print(f"3 formation tracker: {int((saved > 0).sum())} cells with pending counts (max {saved.max()}) restored")

        # 4 older checkpoint
        sim, sink = build(tmp, steps=4)
        run_dir = run(sim)
        for manifest_path in (run_dir / "checkpoints").glob("step_*/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("sink_model_version", None)
            manifest.pop("sink_tracker", None)
            manifest["simulation_config"].pop("new_sink_settings", None)
            manifest["simulation_config"]["class_switches"]["sink_class"] = {"bondi_local": True, "uldm_cross_section_scale": 5.0}
            for component in manifest["components"]:
                component["metadata"].pop("settings", None)
                component["metadata"].pop("counters", None)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        message = expect_error(lambda: load(run_dir), "accept_legacy_uldm_model")
        print(f"4 older checkpoint with the ULDM absorption on is rejected: {message[:90]}...")
        accepted = sink_of(load(run_dir, accept_legacy_uldm_model=True))
        assert accepted.bondi_local is True and accepted.uldm_cross_section_scale == 5.0 and "uldm_model" not in accepted.__dict__
        assert getattr(SinkNBody, "bondi_local") == class_defaults["bondi_local"]
        for manifest_path in (run_dir / "checkpoints").glob("step_*/manifest.json"):            # same checkpoint, absorption off
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["simulation_config"]["class_switches"]["simulation"]["sink_accretion_uldm"] = False
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        older = sink_of(load(run_dir))
        assert older.bondi_local is True and older.uldm_cross_section_scale == 5.0
        print("4 older checkpoint without the absorption loads; the class-level settings of the file went to the instance only")

        # 5 two independent simulations in one process
        sim_a, sink_a = build(tmp, steps=4, uldm_model="hui", uldm_min_speed=0.5)
        sim_b, sink_b = build(tmp, steps=4, uldm_model="area", uldm_kernel_sigma=0.6, bondi_local=True)
        dir_a, dir_b = run(sim_a), run(sim_b)
        loaded_a, loaded_b = sink_of(load(dir_a)), sink_of(load(dir_b))
        assert (loaded_a.uldm_model, loaded_a.uldm_min_speed, loaded_a.uldm_kernel_sigma, loaded_a.bondi_local) == ("hui", 0.5, None, False)
        assert (loaded_b.uldm_model, loaded_b.uldm_kernel_sigma, loaded_b.bondi_local) == ("area", 0.6, True)
        assert loaded_a.uldm_cross_section_scale == sink_a.uldm_cross_section_scale
        assert all(getattr(SinkNBody, n) == v for n, v in class_defaults.items())
        print("5 two simulations with different sink settings: each is restored with its own")

        # 6 uninterrupted vs resumed
        sim, sink = build(tmp, steps=8, uldm_kernel_sigma=0.9)
        run_dir = run(sim)
        reference = {"psi": cp.asnumpy(sim.wave_functions[0].psi).copy(), "sink": sink_of(sim)}
        reference_arrays = {n: cp.asnumpy(getattr(reference["sink"], n)).copy()
                            for n in ("positions", "velocities", "mass_bh", "mass_res", "masses", "mass_bh_pending", "velocity_pending")}
        reference_counters = (reference["sink"].total_accreted_mass, reference["sink"].E_diss_uldm_total,
                              reference["sink"].uldm_regularized_count)
        mid = load(checkpoint(run_dir, 4))
        with redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mid.resume()
        resumed_sink = sink_of(mid)
        psi_diff = float(np.abs(cp.asnumpy(mid.wave_functions[0].psi) - reference["psi"]).max()) / float(np.abs(reference["psi"]).max())
        print(f"6 interrupted at step 4 and resumed vs uninterrupted: psi {psi_diff:.1e}")
        assert psi_diff < 1.0e-12
        for name, value in reference_arrays.items():
            now = cp.asnumpy(getattr(resumed_sink, name))
            scale_ = max(np.abs(value).max(), 1.0e-300)
            diff = np.abs(now - value).max() / scale_
            print(f"   {name:16s} max relative difference {diff:.1e}")
            assert diff < 1.0e-12, name
        assert (resumed_sink.total_accreted_mass, resumed_sink.E_diss_uldm_total, resumed_sink.uldm_regularized_count) == reference_counters \
            or abs(resumed_sink.total_accreted_mass / reference_counters[0] - 1.0) < 1.0e-12
        assert reference["sink"].total_accreted_mass > 0.0

        # 7 invalid configurations
        sim, sink = build(tmp, steps=4)
        extra = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e6], initial_positions=[[0.0, 0.0, 0.0]],
                          initial_velocities=[[0.0, 0.0, 0.0]])
        expect_error(lambda: sim.add_baryons(extra), "exactly one SinkNBody")
        run_dir = run(sim)
        for manifest_path in (run_dir / "checkpoints").glob("step_*/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["components"].append(dict(manifest["components"][0]))
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        expect_error(lambda: load(run_dir), "SinkNBody components")
        print("7 a second SinkNBody is rejected when added and when found in a manifest")

        # 8 pending reservoir mass survives a checkpoint taken after the transfer and before the drain; the drain after the restore
        # moves the represented and the pending mass exactly (reservoir_tau = 1e30 during the run: nothing is drained there)
        from fractions import Fraction

        def pair(s, name):
            return Fraction(float(getattr(s, name)[0])) + Fraction(float(getattr(s, name + "_pending")[0]))

        sim, sink = build(tmp, steps=4, pending=True, uldm_to_reservoir=True, reservoir_tau=1.0e30)
        sink.mass_res = cp.asarray([M_BH])
        sink.masses = sink.mass_bh + sink.mass_res
        run_dir = run(sim)
        final = sink_of(sim)
        restored = sink_of(load(run_dir))
        assert float(restored.mass_res_pending[0]) == float(final.mass_res_pending[0]) != 0.0, "pending reservoir mass not restored"
        assert float(restored.mass_res[0]) > M_BH, "the run absorbed nothing into the reservoir"
        bh0, res0 = pair(restored, "mass_bh"), pair(restored, "mass_res")
        restored.reservoir_tau = 0.0
        restored.drain_reservoir(H)
        final.reservoir_tau = 0.0
        final.drain_reservoir(H)
        assert float(restored.mass_res[0]) == 0.0 and float(restored.mass_res_pending[0]) == 0.0
        assert abs(pair(restored, "mass_bh") - bh0 - res0) <= Fraction(1, 10 ** 22) and abs(pair(restored, "mass_res")) == 0
        assert all(np.array_equal(cp.asnumpy(getattr(restored, n)), cp.asnumpy(getattr(final, n))) for n in
                   ("mass_bh", "mass_bh_pending", "mass_res", "mass_res_pending", "masses")), "restored drain differs from the in-memory one"
        print(f"8 checkpoint after the transfer, before the drain: pending {float(final.mass_res_pending[0]):.1e} restored; the drain "
              f"after the restore empties the reservoir exactly and equals the in-memory drain")
        print("PASS: sink settings, pending accumulators, counters and the formation tracker survive a checkpoint; legacy files are "
              "rejected or migrated explicitly; resumed == uninterrupted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

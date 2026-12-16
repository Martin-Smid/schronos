"""Test: checkpoint / restart of a configuration with N-body particles (psi + Baryons + one sink with ULDM absorption).

The CIC deposit of the particles uses atomicAdd on the GPU, so the summation order of the particles in a cell is not fixed and two
UNINTERRUPTED runs from identical initial conditions differ at rounding level (measured with study_restart_reproducibility.py, 10 runs:
psi 6e-16, velocities 2e-16 and sink angular momentum 3e-15 of their maxima; restarts from the same checkpoint scatter by the same amount). Therefore:

a) serialization is tested BITWISE: everything stored in the checkpoint (psi, all component arrays, accumulators and counters of the
   sink, sink tracker, step, time) read back right after loading equals the live state at the moment of saving;
b) the continuation is tested against the measured scatter of uninterrupted runs: tolerances (relative to the scale of each quantity,
   see TOLERANCE) are 10-100 x the largest scatter seen between 10 uninterrupted runs, and the scatter between two uninterrupted runs
   of this test is asserted to be inside the same tolerance (so the tolerance cannot hide a restart error that a repeated run does not show).
Positions and the sink reservoir mass were identical in all measured runs, but are compared with the same tolerance (no bitwise claim)."""

from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cupy as cp
import numpy as np

import schronos.Classes.Evolution_Class as evolution_module
from schronos.Classes.Simulation_Class import Simulation_Class
import test_restart_bitwise as base

K = base.K
SINK_VALUES = ("masses", "mass_bh", "mass_res", "mass_bh_pending", "mass_res_pending", "velocity_pending", "angular_momentum")
# relative tolerance of the continuation, in units of the scale of the quantity; measured scatter of 10 uninterrupted runs: psi 6e-16,
# velocities 2e-16, angular momentum 3e-15, mass_bh_pending 6e-4 of ITS OWN value (a 4e-11 absolute residue of a cancellation, 1e5 x below the rounding of the
# 1e9 mass it belongs to), hence the pending quantities are measured against the sink mass / velocity scale
TOLERANCE = 3e-14


def full_state(sim, step, time, tracker):
    out = {"step": step, "time": time, "E_diss_sponge_total": float(sim.E_diss_sponge_total), "psi": cp.asnumpy(sim.wave_functions[0].psi)}
    if tracker is not None:
        out["sink_tracker"] = np.asarray(cp.asnumpy(tracker))
    for b in sim.baryonic_matter:
        n = type(b).__name__
        for name in ("positions", "velocities") + SINK_VALUES:
            if hasattr(b, name):
                out[f"{n}.{name}"] = cp.asnumpy(getattr(b, name)).copy()
        if n == "SinkNBody":
            for name in ("E_diss_formation_total", "E_diss_kin_total", "E_diss_kin_last", "E_diss_merge_total", "total_accreted_mass",
                         "E_diss_uldm_total"):
                out[f"{n}.{name}"] = float(getattr(b, name, 0.0))
            for name in b.INSTANCE_COUNTERS:
                out[f"{n}.counter.{name}"] = repr(getattr(b, name))
    return out


def run_uninterrupted(tmp, live):
    """One uninterrupted run; the live state at the moment of the checkpoint (step K) is captured into live."""
    original = evolution_module.save_checkpoint

    def capturing(simulation, wave_functions, scribe, current_step, current_time, *args, **kwargs):
        tracker = getattr(getattr(simulation, "evolution", None), "sink_tracker", None)
        live[int(current_step)] = full_state(simulation, int(current_step), float(current_time),
                                             None if tracker is None else tracker.threshold_counter)
        return original(simulation, wave_functions, scribe, current_step, current_time, *args, **kwargs)

    evolution_module.save_checkpoint = capturing
    try:
        sim = base.build(tmp, particles=True)
        base.quiet(lambda: sim.evolve(save_every=K, diagnostics_every=K))
    finally:
        evolution_module.save_checkpoint = original
    return sim, Path(sim.snapshot_directory) / "checkpoints" / f"step_{K:08d}" / "manifest.json"


def scatter(a, b):
    """Per-quantity max |a - b| / scale (scale: sink mass for the masses, max |velocity| for the velocity-like ones, own maximum otherwise)."""
    out = {}
    for name, x in a.items():
        if not isinstance(x, np.ndarray) or name.endswith("tracker"):
            continue
        field = name.split(".")[-1]
        if field in ("mass_bh_pending", "mass_res_pending"):
            reference = a["SinkNBody.masses"]
        elif field == "velocity_pending":
            reference = a["SinkNBody.velocities"]
        else:
            reference = x
        out[name] = float(np.abs(x - b[name]).max()) / max(float(np.abs(reference).max()), 1e-300)
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="restart_particles_")
    live = {}
    first, manifest = run_uninterrupted(tmp, live)
    final_first = full_state(first, 2 * K, 0.0, None)
    assert float(first.baryonic_matter[-1].mass_res[0]) > 0.0, "sink absorbed nothing: the test would prove little"

    # a) serialization: the loaded state is bitwise the live state at the checkpoint
    loaded = base.quiet(lambda: Simulation_Class.from_checkpoint(str(manifest)))
    tracker = loaded._restart_sink_tracker
    after_load = full_state(loaded, int(loaded.current_step), float(loaded.current_time), tracker)
    bad = [k for k, v in live[K].items() if not np.array_equal(np.asarray(v), np.asarray(after_load[k]))]
    assert not bad, f"checkpoint round trip is not bitwise identical: {bad}"
    print(f"  a) loaded checkpoint == live state at step {K}: {len(live[K])} quantities bitwise identical (incl. step, time, counters, tracker)")

    # b) continuation: restart from that checkpoint, a second uninterrupted run, both against the first one
    base.quiet(loaded.resume)
    resumed = full_state(loaded, 2 * K, 0.0, None)
    second, _ = run_uninterrupted(tempfile.mkdtemp(prefix="restart_particles_"), {})
    final_second = full_state(second, 2 * K, 0.0, None)
    restart_diff, repeat_diff = scatter(final_first, resumed), scatter(final_first, final_second)
    failures = []
    for name in restart_diff:
        print(f"  b) {name:32s} restart {restart_diff[name]:9.2e}   repeated uninterrupted run {repeat_diff[name]:9.2e}   tolerance {TOLERANCE:.0e}")
        for label, value in (("restart", restart_diff[name]), ("repeated run", repeat_diff[name])):
            if value > TOLERANCE:
                failures.append(f"{name} ({label}: {value:.2e} > {TOLERANCE:.0e})")
    assert not failures, f"continuation outside the measured numerical scatter: {failures}"
    print("PASS: checkpoint serialization is bitwise; the restart of the particle configuration stays within the scatter of uninterrupted runs")


if __name__ == "__main__":
    main()

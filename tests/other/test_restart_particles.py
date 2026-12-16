"""Test: checkpoint / restart of a configuration with N-body particles (psi + Baryons + one sink with ULDM absorption).

The CIC deposit of the particles uses atomicAdd on the GPU, so the summation order of the particles in a cell is not fixed and two
UNINTERRUPTED runs from identical initial conditions differ at rounding level (measured with study_restart_reproducibility.py, 10 runs:
psi 6e-16, velocities 2e-16 and sink angular momentum 3e-15 of their maxima; restarts from the same checkpoint scatter by the same amount). Therefore:

a) serialization is tested BITWISE: everything stored in the checkpoint (psi, all component arrays, accumulators and counters of the
   sink, sink tracker, step, time) read back right after loading equals the live state at the moment of saving;
b) continuations from steps 9 and 10 are compared after every step with the uninterrupted run.
   Integer counters, clock and event types must agree exactly. Floating-point tolerances use
   ten calibration runs. An additional uninterrupted run checks the same bounds separately.
   Pending values are checked bitwise at load and by repeated sub-ULP credits separately.
"""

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


def flatten(out, key, value):
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(out, f"{key}.{k}", v)
    elif isinstance(value, (list, tuple)):
        out[key + ".length"] = len(value)
        for i, v in enumerate(value):
            flatten(out, f"{key}.{i}", v)
    elif isinstance(value, cp.ndarray):
        out[key] = cp.asnumpy(value)
    else:
        out[key] = value


def full_state(sim, step, time, tracker):
    assert tracker is not None
    out = dict(step=step, time=time, E_diss_sponge_total=float(sim.E_diss_sponge_total),
               tracker=cp.asnumpy(tracker).copy())
    for i, wf in enumerate(sim.wave_functions):
        out[f"psi.{i}"] = cp.asnumpy(wf.psi)
    for i, b in enumerate(sim.baryonic_matter):
        prefix = f"{i}.{type(b).__name__}"
        names = ["positions", "velocities"]
        if type(b).__name__ == "SinkNBody":
            names.extend(SINK_VALUES + ("E_diss_formation_total", "E_diss_kin_total", "E_diss_kin_last",
                                        "E_diss_merge_total", "total_accreted_mass", "accretion_history",
                                        "N") + b.INSTANCE_COUNTERS)
        else:
            names.extend(["m_particle"])
        for name in names:
            flatten(out, prefix + "." + name, getattr(b, name))
    return out


def final_state(sim):
    assert sim.current_step == 2 * K and sim.current_time == 2 * K * base.H
    return full_state(sim, sim.current_step, sim.current_time, sim.evolution.sink_tracker.threshold_counter)


def compare(a, b, *, exact=False):
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    worst = (0., "")
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        assert x.shape == y.shape and x.dtype == y.dtype, (key, x.dtype, y.dtype)
        if x.dtype.kind in "US":
            assert np.array_equal(x, y), key
            continue
        assert np.isfinite(x).all() and np.isfinite(y).all(), key
        if exact or x.dtype.kind not in "fc" or key == "time" or key.endswith(".1") and ".accretion_history." in key:
            assert x.tobytes() == y.tobytes(), key
            continue
        ref = x
        if ".SinkNBody." in key:
            prefix = key.split(".SinkNBody.")[0] + ".SinkNBody."
            field = key[len(prefix):]
            if field in ("mass_bh_pending", "mass_res_pending", "uldm_last_report.pending_mass"):
                ref = a[prefix + "masses"]
            elif field == "velocity_pending":
                ref = a[prefix + "velocities"]
            elif field == "uldm_last_report.quantization_error":
                ref = a[prefix + "uldm_last_report.dM_expected"]
        err = float(np.max(np.abs(x - y))) / max(float(np.max(np.abs(ref))), 1e-300)
        # Differences of two grid sums suffer cancellation. Ten independent
        # RTX 3070 runs (steps 10..20) gave ~1e-11 for the ULDM energy ledger
        # and ~5e-13 for the momentum removed from psi. These are new scalar
        # checks only. All serialized values above must still match exactly.
        limit = TOLERANCE
        if key.endswith(".E_diss_uldm_total"):
            limit = 1e-10
        elif ".uldm_last_report.dP_psi." in key:
            limit = 5e-12
        assert np.isfinite(err) and err <= limit, (key, err, x, y)
        worst = max(worst, (err, key))
    return worst


def run(tmp, loaded=None):
    original = evolution_module.save_checkpoint
    live = {}

    def capturing(simulation, wave_functions, scribe, current_step, current_time, *args, **kwargs):
        tracker = simulation.evolution.sink_tracker
        live[current_step] = full_state(simulation, current_step, current_time, tracker.threshold_counter)
        return original(simulation, wave_functions, scribe, current_step, current_time, *args, **kwargs)

    evolution_module.save_checkpoint = capturing
    try:
        if loaded is None:
            sim = base.build(tmp, particles=True)
            sim._sink_cfg = dict(density_threshold=1.0, consecutive_steps=100, check_interval=1)
            base.quiet(lambda: sim.evolve(save_every=1, diagnostics_every=K))
        else:
            sim = loaded
            base.quiet(sim.resume)
    finally:
        evolution_module.save_checkpoint = original
    compare(live[2*K], final_state(sim), exact=True)
    return sim, live


def check_pending():
    from schronos.Classes.Nbody_classes.Sink_N_Body import _credit

    value = cp.asarray([1.0], dtype=cp.float64)
    pending = cp.zeros_like(value)
    ulp = np.spacing(1.)
    for j in range(1, 18):
        value, pending = _credit(value, pending, cp.asarray([ulp / 8]))
        # Express both parts in ULPs before adding to avoid rounding the reference.
        assert (value.item() - 1.) / ulp + pending.item() / ulp == j / 8
    assert value.item() == 1. + 2 * ulp


def main():
    check_pending()
    with tempfile.TemporaryDirectory(prefix="restart_particles_") as tmp:
        first, states = run(tmp)
        assert float(first.baryonic_matter[-1].mass_res[0]) > 0
        with tempfile.TemporaryDirectory() as repeat:
            _, control = run(repeat)
            print("Independent repeat", compare(states[2*K], control[2*K]))
        for k in (K, K-1):
            manifest = Path(first.snapshot_directory) / "checkpoints" / f"step_{k:08d}" / "manifest.json"
            loaded = base.quiet(lambda: Simulation_Class.from_checkpoint(str(manifest)))
            snapshot = full_state(loaded, loaded.current_step, loaded.current_time, loaded._restart_sink_tracker)
            assert np.any(snapshot["tracker"])
            compare(states[k], snapshot, exact=True)
            _, resumed = run(tmp, loaded)
            assert resumed[k+1]["1.SinkNBody.accretion_history.length"] > snapshot["1.SinkNBody.accretion_history.length"]
            for j in range(k+1, 2*K+1):
                compare(states[j], resumed[j])
            print("Round trip and continuation", k, len(snapshot), "fields")
    print("PASS: particle restart, counters and absorption history")
    return True


if __name__ == "__main__":
    main()

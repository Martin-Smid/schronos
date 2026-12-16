"""Study: serialization identity of checkpoints and run-to-run reproducibility of the continuation (see docs: checkpoints).
Config 'full' = test_restart_bitwise (psi + Baryons + sink); 'nopart' = same without Baryons (no atomic CIC deposit of particles).
Usage: python study_restart_reproducibility.py [full|nopart] [N_RUNS] [OUT.csv]"""
from pathlib import Path
import io, sys, tempfile, itertools, shutil
from contextlib import redirect_stdout

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cupy as cp
import numpy as np
import test_restart_bitwise as T
from schronos.Classes.Simulation_Class import Simulation_Class
import schronos.Classes.Evolution_Class as EV

MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
NRUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = sys.argv[3] if len(sys.argv) > 3 else None


def build(tmp):
    return T.build(tmp, particles=MODE == "full")


def full_state(sim, step, time, tracker):
    out = {"step": step, "time": time, "E_diss_sponge_total": float(sim.E_diss_sponge_total),
           "psi": cp.asnumpy(sim.wave_functions[0].psi)}
    if tracker is not None:
        out["sink_tracker"] = np.asarray(cp.asnumpy(tracker))
    for b in sim.baryonic_matter:
        n = type(b).__name__
        for name in ("positions", "velocities", "masses", "mass_bh", "mass_res", "mass_bh_pending", "mass_res_pending",
                     "velocity_pending", "angular_momentum"):
            if hasattr(b, name):
                out[f"{n}.{name}"] = cp.asnumpy(getattr(b, name))
        if n == "SinkNBody":
            for name in ("E_diss_formation_total", "E_diss_kin_total", "E_diss_kin_last", "E_diss_merge_total", "total_accreted_mass",
                         "E_diss_uldm_total"):
                out[f"{n}.{name}"] = float(getattr(b, name, 0.0))
            for name in b.INSTANCE_COUNTERS:
                out[f"{n}.counter.{name}"] = repr(getattr(b, name))
    return out


captured = {}
orig_save = EV.save_checkpoint


def capturing_save(simulation, wave_functions, scribe, current_step, current_time, *a, **k):
    tr = getattr(getattr(simulation, "evolution", None), "sink_tracker", None)
    captured[int(current_step)] = {kk: (v.copy() if isinstance(v, np.ndarray) else v) for kk, v in
                        full_state(simulation, int(current_step), float(current_time), None if tr is None else tr.threshold_counter).items()}
    return orig_save(simulation, wave_functions, scribe, current_step, current_time, *a, **k)


EV.save_checkpoint = capturing_save


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def scale(a):
    return max(float(np.abs(a).max()), 1e-300) if np.size(a) else 1.0


tmp = tempfile.mkdtemp(prefix="restart_repro_")
finals, ckpts, load_bad = [], [], []
for i in range(NRUNS):                                   # uninterrupted runs; each writes its own checkpoint at step K
    sim = build(tmp)
    T.quiet(lambda: sim.evolve(save_every=T.K, diagnostics_every=T.K))
    run_dir = Path(sim.snapshot_directory)
    manifest = run_dir / "checkpoints" / f"step_{T.K:08d}" / "manifest.json"
    live_at_K = captured[T.K]
    finals.append(full_state(sim, 2 * T.K, 0.0, None))
    ckpts.append(manifest)
    # (a) serialization: the state right after loading equals the live state at the moment of saving, before any further step
    loaded = T.quiet(lambda: Simulation_Class.from_checkpoint(str(manifest)))
    ld = full_state(loaded, int(loaded.current_step), float(loaded.current_time), loaded._restart_sink_tracker)
    bad = [k for k in live_at_K if k != "sink_tracker" and not same(live_at_K[k], ld[k])]  # includes step, time, counters, accumulators
    if "sink_tracker" in live_at_K and not same(live_at_K["sink_tracker"], ld["sink_tracker"]):
        bad.append("sink_tracker")
    load_bad.append(bad)
print(f"[{MODE}] (a) loaded checkpoint vs live state at save time, {NRUNS} runs: differing quantities per run = {load_bad}")
keys = [k for k in finals[0] if k not in ("step", "time", "E_diss_sponge_total") and not isinstance(finals[0][k], str)]
resumed = []
for i in range(NRUNS):                                   # restarts from the SAME checkpoint (run 0)
    m = T.quiet(lambda: Simulation_Class.from_checkpoint(str(ckpts[0])))
    T.quiet(m.resume)
    resumed.append(full_state(m, 2 * T.K, 0.0, None))
own = []
for i in range(NRUNS):                                   # restart of each run from its own checkpoint (the test_restart_bitwise pairing)
    m = T.quiet(lambda: Simulation_Class.from_checkpoint(str(ckpts[i])))
    T.quiet(m.resume)
    own.append(full_state(m, 2 * T.K, 0.0, None))


def spread(A, B, same_group):
    pairs = itertools.combinations(range(len(A)), 2) if same_group else itertools.product(range(len(A)), range(len(B)))
    res = {}
    for k in keys:
        s, n_id, n = scale(finals[0][k]), 0, 0
        worst = 0.0
        for p, q in pairs if False else (itertools.combinations(range(len(A)), 2) if same_group else itertools.product(range(len(A)), range(len(B)))):
            d = float(np.abs(A[p][k] - B[q][k]).max())
            worst = max(worst, d); n += 1; n_id += d == 0.0
        res[k] = (worst / s, n_id, n)
    return res


UU, RR, UR = spread(finals, finals, True), spread(resumed, resumed, True), spread(finals, resumed, False)
OW = {k: max(float(np.abs(finals[i][k] - own[i][k]).max()) for i in range(NRUNS)) / scale(finals[0][k]) for k in keys}
rows = []
print(f"{'quantity':34s} {'U-U max rel':>11s} {'ident':>7s} {'R-R(same ckpt)':>14s} {'ident':>7s} {'U-R':>10s} {'own ckpt U-R':>12s}")
for k in keys:
    print(f"{k:34s} {UU[k][0]:11.2e} {UU[k][1]:3d}/{UU[k][2]:<3d} {RR[k][0]:14.2e} {RR[k][1]:3d}/{RR[k][2]:<3d} {UR[k][0]:10.2e} {OW[k]:12.2e}")
    rows.append((MODE, k, UU[k][0], UU[k][1], UU[k][2], RR[k][0], RR[k][1], RR[k][2], UR[k][0], OW[k]))
if OUT:
    import csv
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "quantity", "uu_max_rel", "uu_identical", "uu_pairs", "rr_max_rel", "rr_identical", "rr_pairs", "ur_max_rel", "own_ckpt_max_rel"])
        w.writerows(rows)
shutil.rmtree(tmp, ignore_errors=True)

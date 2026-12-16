"""Profile of the solver step with baryons (measurement script, not a test; solver files are NOT modified: everything is wrapped or
monkeypatched from the outside, in this process only). Set-ups are copied from benchmark_performance.py.

Modes (--mode):
  timeline  per-operation table of one step (cupy synchronize around every wrapped call; the time of a call is split into CPU/launch
            time = until the call returns, and GPU wait = extra time until the stream is idle) + number of calls per step; cases
            none / particles / sink / sink_smooth / particles+sink; diagnostics off, and diagnostics every 3 steps
  nsys      the same loop with NVTX ranges and cudaProfilerStart/Stop around K steps (run under `nsys profile --capture-range=
            cudaProfilerApi`); then `--mode nsys_report --file x.sqlite` counts API calls / kernels / syncs per step and per NVTX range
  cprof     cProfile (cumulative / own time, Python side) of --steps steps, without any synchronisation in between
  diag      diagnostics step: pieces of compute_total_energy, FFT count, and the cost of the synchronised-energy closing half kick
  snapshot  where the time of a snapshot write goes (asnumpy / disk / radial profile / checkpoint / rotation curves)
  experiment  monkeypatched candidate optimisations (only in this process) with a bitwise equality check against the original
Run from the repository root, e.g.  python tests/ULDM/profile_baryon_step.py --mode timeline --N 128
Output (git-ignored): tests/ULDM/results/profiling/. Simulation folders are given a unique snapshot_directory and deleted afterwards."""
import argparse, atexit, cProfile, io, os, pstats, shutil, sqlite3, statistics, sys, time, uuid
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

M_SOL, M_EV, L, H = 53_090_064.0, 2.5e-22, 20.0, 0.001
NEVER = 10 ** 9
pc = time.perf_counter
ROOTS = []                                  # output folders created by this script (removed at exit)
atexit.register(lambda: [shutil.rmtree(r, ignore_errors=True) for r in ROOTS])
CASES = {"none": (0, False, False), "particles_1e4": (10_000, False, False), "particles_1e5": (100_000, False, False),
         "sink": (0, True, False), "sink_smooth": (0, True, True), "particles_1e5+sink": (100_000, True, False)}


def cp_():
    import cupy
    return cupy


def sync():
    cp_().cuda.Stream.null.synchronize()


# ----------------------------------------------------------------------------------------------------------------- set-ups (copied)
def make_extra(n_particles, sink, smooth=False):
    def extra(sim):
        import cupy as cp
        from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
        from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
        cp.random.seed(1)
        if n_particles:
            sim.add_baryons(Baryons(simulation=sim, N_particles=n_particles, total_mass=1.0e6, init_profile="hernquist",
                                    scale_radius=1.0, truncation_radius=6.0, vel_sigma=0.05))
        if sink:
            sim.add_baryons(SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e5], initial_positions=[[0.0, 0.0, 0.0]],
                                      initial_velocities=[[0.0, 0.0, 0.0]], capture_radius=2.5 * min(sim.dx),
                                      softening_length=1.5 * min(sim.dx), reservoir_tau=0.01, smooth_force=smooth))
    return extra


def build(N, steps, case):
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_vector_class import Wave_vector_class
    n, sink, smooth = CASES[case]
    root = str(ROOT / "schronos_output" / f"profbaryon_{uuid.uuid4().hex[:10]}")     # unique output folder of this script only
    ROOTS.append(root)
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=steps * H, h=H, order_of_evolution=2,
                           use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False, output_root=root)
    sim.strict_time_step = False
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                          st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                          desired_soliton_mass=M_SOL))
    if n or sink:
        make_extra(n, sink, smooth)(sim)
    sim.initialize_simulation()
    return sim


def evolve_quiet(sim, **kw):
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return sim.evolve(**kw)


def cleanup(sim):
    d = getattr(sim.evolution.scribe, "snapshot_directory", None)
    if d and "profbaryon_" in str(d):
        shutil.rmtree(str(Path(d).parent), ignore_errors=True)


def free_gpu():
    import gc
    cp = cp_()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


# ----------------------------------------------------------------------------------------------------------------- wrapping
OPS = [("ev", "_kick_all_wave_functions", "kick_all"), ("ev", "_compute_gravity_fields", "gravity_fields"),
       ("ev", "_compute_sink_potential_analytic_kspace", "sink_potential_kspace"), ("ev", "_baryon_environment", "baryon_environment"),
       ("ev", "_sink_environment_forces", "sink_env_forces"), ("ev", "_set_gas_potential", "set_gas_potential"),
       ("ev", "_drift_all_wave_functions", "psi_drift"), ("ev", "_compute_total_density", "total_density"),
       ("ev", "_density_max_location", "max_location"), ("ev", "compute_total_energy", "diagnostics"),
       ("ev", "_log_energy_synchronised", "diag_sync_wrapper"),
       ("prop", "solve_poisson", "solve_poisson"), ("prop", "compute_force_grids_from_potential", "force_grids_fft"),
       ("prop", "compute_total_propagator", "kick_exp"),
       ("scribe", "record_max_location", "max_location_log"), ("scribe", "log_energy_detailed", "energy_log_write"),
       ("scribe", "setup_directories", "once_setup"), ("scribe", "save_initial_states", "once_setup"),
       ("scribe", "save_final_state", "once_setup"), ("scribe", "save_run_config", "once_setup"),
       ("ev", "_finalize_evolution", "once_setup"), ("ev", "_compute_and_save_radial_profile", "once_profile"),
       ("diagn", "_compute_kinetic_energy", "diag_kinetic"), ("diagn", "_compute_potential_energy", "diag_potential")]
FFTS = ["fftn", "ifftn", "rfftn", "irfftn"]


class Prof:
    """mode 'sync': exclusive CPU/GPU-wait time per label; mode 'nvtx': only NVTX ranges (no synchronisation)."""

    def __init__(self, mode="sync"):
        self.mode = mode
        self.excl, self.wait, self.count = defaultdict(float), defaultdict(float), defaultdict(int)
        self.stack, self.undo = [], []

    def wrap(self, obj, name, label):
        fn = getattr(obj, name, None)
        if fn is None:
            return
        prof, cp = self, cp_()

        def w(*a, **k):
            if prof.mode == "nvtx":
                cp.cuda.nvtx.RangePush(label)
                try:
                    return fn(*a, **k)
                finally:
                    cp.cuda.nvtx.RangePop()
            sync()
            fr = [0.0]
            prof.stack.append(fr)
            t0 = pc()
            try:
                r = fn(*a, **k)
            finally:
                t1 = pc()
                sync()
                t2 = pc()
                prof.stack.pop()
            incl = t2 - t0
            if prof.stack:
                prof.stack[-1][0] += incl
            prof.excl[label] += incl - fr[0]
            prof.wait[label] += t2 - t1
            prof.count[label] += 1
            return r

        setattr(obj, name, w)
        self.undo.append((obj, name, fn, name in getattr(obj, "__dict__", {})))

    def install(self, sim):
        cp = cp_()
        ev = sim.evolution
        objs = {"ev": ev, "prop": ev.propagator, "scribe": ev.scribe, "diagn": ev.diagnostics}
        for o, n, lab in OPS:
            self.wrap(objs[o], n, lab)
        for b in sim.baryonic_matter:
            c = b.__class__.__name__
            for n, lab in [("drift", "drift"), ("_interpolate_force_trilinear", "interp"), ("deposit_to_grid", "deposit"),
                           ("_reciprocal_environment_acceleration", "sink_reciprocal"), ("_pair_accelerations", "sink_pairs"),
                           ("_prepare_force_spectra", "sink_force_spectra")]:
                self.wrap(b, n, f"{lab}[{c}]")
        for n in FFTS:
            self.wrap(cp.fft, n, "fft")

    def remove(self):
        for obj, name, fn, inst in reversed(self.undo):
            if inst:
                setattr(obj, name, fn)
            else:
                try:
                    delattr(obj, name)
                except AttributeError:
                    pass
        self.undo = []


def step_stamps(sim, hook=None):
    """Wrap _perform_evolution_step: synchronise and time-stamp at the start of every step (the loop reads the max location back
    anyway), optional hook(step)."""
    stamps = []
    orig = sim.evolution._perform_evolution_step

    def timed(wave_functions, total_density, step, save_step):
        sync()
        stamps.append((step, pc()))
        if hook:
            hook(step)
        return orig(wave_functions, total_density, step, save_step)

    sim.evolution._perform_evolution_step = timed
    return stamps


# ----------------------------------------------------------------------------------------------------------------- timeline
def run_plain(N, case, steps, diag, warm=6):
    """Un-instrumented ms/step: median of steps without diagnostics, median extra of diagnostics steps."""
    sim = build(N, steps, case)
    stamps = step_stamps(sim)
    sync()
    evolve_quiet(sim, save_every=NEVER, diagnostics_every=diag or NEVER)
    sync()
    cleanup(sim)
    iv = [(((a[0] + 1) % diag == 0) if diag else False, b[1] - a[1]) for a, b in zip(stamps, stamps[1:])][warm:]
    plain = statistics.median(t for d, t in iv if not d) * 1e3
    dg = [t for d, t in iv if d]
    return plain, (statistics.median(dg) * 1e3 - plain if dg else float("nan")), statistics.mean(t for _, t in iv) * 1e3


def mode_timeline(a):
    cp = cp_()
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"GPU {name}", flush=True)
    out = []
    for N in a.N:
        for case in a.cases:
            for diag in (0, 3):
                free_gpu()
                evolve_quiet(build(N, 3, case), save_every=NEVER, diagnostics_every=NEVER)         # warm-up: plans, kernels
                plain, extra, mean_all = run_plain(N, case, a.steps, diag)
                sim = build(N, a.steps, case)
                prof = Prof("sync")
                prof.install(sim)
                stamps = step_stamps(sim)
                sync()
                t0 = pc()
                evolve_quiet(sim, save_every=NEVER, diagnostics_every=diag or NEVER)
                sync()
                wall = pc() - t0
                prof.remove()
                cleanup(sim)
                S = a.steps
                lab = sorted((k for k in prof.excl if not k.startswith("once_")), key=lambda k: -prof.excl[k])
                tot = sum(prof.excl[k] for k in lab)
                loop = stamps[-1][1] - stamps[0][1]
                hdr = (f"\n=== N={N} case={case} diag_every={diag or 'off'}: un-instrumented {plain:.2f} ms/step (median, no diagnostics), "
                       f"diagnostics extra {extra:.2f} ms/call, mean {mean_all:.2f} ms/step; instrumented loop {loop / (S - 1) * 1e3:.2f} ms/step")
                print(hdr, flush=True)
                print(f"{'operation':44s} {'ms/step':>8s} {'cpu':>8s} {'gpu-wait':>8s} {'calls/step':>10s}")
                for k in lab:
                    print(f"{k:44s} {prof.excl[k] / S * 1e3:8.3f} {(prof.excl[k] - prof.wait[k]) / S * 1e3:8.3f} "
                          f"{prof.wait[k] / S * 1e3:8.3f} {prof.count[k] / S:10.2f}")
                print(f"{'sum of listed (exclusive)':44s} {tot / S * 1e3:8.3f}   (instrumented loop minus once_* and sum = glue: "
                      f"{loop / (S - 1) * 1e3 - tot / S * 1e3:.3f} ms/step)")
                for k in lab:
                    out.append(dict(N=N, case=case, diag=diag, op=k, ms_step=prof.excl[k] / S * 1e3,
                                    cpu_ms=(prof.excl[k] - prof.wait[k]) / S * 1e3, wait_ms=prof.wait[k] / S * 1e3,
                                    calls=prof.count[k] / S, plain=plain))
    import pandas as pd
    a.outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.outdir / f"timeline_{a.tag}.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------- nsys
def mode_nsys(a):
    cp = cp_()
    N, case = a.N[0], a.cases[0]
    K, W = a.steps, 8
    sim = build(N, K + W + 2, case)
    prof = Prof("nvtx")
    prof.install(sim)
    state = {}

    def hook(step):
        if step == W:
            sync()
            cp.cuda.runtime.profilerStart()
            cp.cuda.nvtx.RangePush("STEP_WINDOW")
        if step == W + K:
            sync()
            cp.cuda.nvtx.RangePop()
            cp.cuda.runtime.profilerStop()
        if W <= step < W + K:
            if "open" in state:
                cp.cuda.nvtx.RangePop()
            cp.cuda.nvtx.RangePush("one_step")
            state["open"] = True
        elif "open" in state:
            cp.cuda.nvtx.RangePop()
            state.pop("open")

    step_stamps(sim, hook)
    evolve_quiet(sim, save_every=NEVER, diagnostics_every=a.diag or NEVER)
    prof.remove()
    cleanup(sim)


def mode_nsys_report(a):
    con = sqlite3.connect(str(a.file))
    cur = con.cursor()
    tables = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
    print("tables:", sorted(t for t in tables if "PYTHON" in t.upper() or "CALLCHAIN" in t.upper() or "BACKTRACE" in t.upper()), flush=True)
    K = a.steps
    names = dict(cur.execute("select id, value from StringIds"))
    rt = cur.execute("select start, end, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    rt = [(s, e, names[n].split("_v")[0], t) for s, e, n, t in rt]
    kern = cur.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    mem = cur.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    ms = cur.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET").fetchall() if "CUPTI_ACTIVITY_KIND_MEMSET" in tables else []
    nv = cur.execute("select start, end, text, globalTid from NVTX_EVENTS where end is not null and text is not null").fetchall()
    win = [r for r in nv if r[2] == "STEP_WINDOW"]
    # NVTX times of this capture are on another clock than the CUPTI ones (same duration): only its duration is used
    lo_t = min(r[0] for r in rt)
    nv = [r for r in nv if r[0] >= lo_t - 1000 and r[2] != "STEP_WINDOW"]       # the op ranges are on the CUPTI clock, only STEP_WINDOW is not
    wall = (win[0][1] - win[0][0]) / 1e9
    print(f"window: {K} steps, wall {wall * 1e3:.1f} ms = {wall / K * 1e3:.2f} ms/step")
    gpu_busy = sum(e - s for s, e, _ in kern) / 1e9
    print(f"kernels: {len(kern) / K:.0f}/step, GPU busy (sum of kernel durations) {gpu_busy / K * 1e3:.2f} ms/step "
          f"= {100 * gpu_busy / wall:.0f} % of wall; memsets {len(ms) / K:.0f}/step")
    cnt = defaultdict(int)
    tim = defaultdict(float)
    for s, e, n, _ in rt:
        cnt[n] += 1
        tim[n] += (e - s) / 1e9
    print("CUDA runtime API calls per step (count, total ms/step in the call):")
    for n in sorted(cnt, key=lambda n: -tim[n])[:14]:
        print(f"  {n:34s} {cnt[n] / K:8.1f} {tim[n] / K * 1e3:8.3f}")
    dtoh = [m for m in mem if m[2] == 2]
    htod = [m for m in mem if m[2] == 1]
    print(f"memcpy DtoH {len(dtoh) / K:.1f}/step ({sum(m[3] for m in dtoh) / K:.0f} B/step), HtoD {len(htod) / K:.1f}/step ({sum(m[3] for m in htod) / K:.0f} B/step)")
    sync_names = [n for n in cnt if "Synchronize" in n]
    print("sync calls per step:", {n: cnt[n] / K for n in sync_names})
    # per NVTX label (innermost range containing the call, same thread)
    rngs = defaultdict(list)
    for s, e, text, tid in nv:
        if text not in ("STEP_WINDOW", "one_step"):
            rngs[0].append((s, e, text))
    for v in rngs.values():
        v.sort(key=lambda r: (r[0], -(r[1] - r[0])))

    def inner(tid, t):
        best = None
        for s, e, text in rngs.get(0, []):
            if s > t:
                break
            if t <= e:
                best = text
        return best or "(outside named ops)"

    per = defaultdict(lambda: defaultdict(int))
    for s, e, n, tid in rt:
        lab = inner(tid, s)
        key = "SYNC" if ("Synchronize" in n or n in ("cudaMemcpy", "cudaMemcpyAsync") and False) else ("launch" if "Launch" in n else None)
        if key:
            per[lab][key] += 1
        if "Memcpy" in n:
            per[lab]["memcpy_api"] += 1
    print(f"{'NVTX op (innermost)':44s} {'launch/step':>11s} {'sync/step':>9s} {'memcpy/step':>11s}")
    for lab in sorted(per, key=lambda l: -per[l]["launch"]):
        print(f"{lab:44s} {per[lab]['launch'] / K:11.1f} {per[lab]['SYNC'] / K:9.1f} {per[lab]['memcpy_api'] / K:11.1f}")
    print("\nkernel names per step (top 12 by count):")
    kc = defaultdict(int)
    for _, _, n in kern:
        kc[names[n]] += 1
    for n in sorted(kc, key=lambda n: -kc[n])[:12]:
        print(f"  {kc[n] / K:7.1f}  {n[:90]}")
    # python backtrace tables, if any
    for t in sorted(tables):
        if "PYTHON" in t.upper() or "BACKTRACE" in t.upper() or "CALLCHAIN" in t.upper():
            print(t, cur.execute(f"select count(*) from {t}").fetchone(), [c[1] for c in cur.execute(f"pragma table_info({t})")])


# ----------------------------------------------------------------------------------------------------------------- cprof
def mode_cprof(a):
    for case in a.cases:
        for diag in (0, 3):
            free_gpu()
            evolve_quiet(build(a.N[0], 3, case), save_every=NEVER, diagnostics_every=NEVER)
            sim = build(a.N[0], a.steps, case)
            sync()
            pr = cProfile.Profile()
            t0 = pc()
            pr.enable()
            evolve_quiet(sim, save_every=NEVER, diagnostics_every=diag or NEVER)
            sync()
            pr.disable()
            wall = pc() - t0
            cleanup(sim)
            print(f"\n=== cProfile N={a.N[0]} case={case} diag={diag or 'off'}: {a.steps} steps, wall {wall:.3f} s (includes set-up/final writes)", flush=True)
            s = io.StringIO()
            st = pstats.Stats(pr, stream=s).sort_stats("tottime")
            st.print_stats(14)
            print("\n".join(l for l in s.getvalue().splitlines() if l.strip())[:3500])
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(26)
            print("\n".join(l for l in s.getvalue().splitlines() if l.strip())[:4500], flush=True)


# ----------------------------------------------------------------------------------------------------------------- diag
def timed(fn, n=20):
    fn()
    sync()
    t = []
    for _ in range(n):
        sync()
        t0 = pc()
        fn()
        sync()
        t.append(pc() - t0)
    return statistics.median(t) * 1e3


def mode_diag(a):
    cp = cp_()
    N = a.N[0]
    for case in a.cases:
        free_gpu()
        sim = build(N, 12, case)
        wfs = evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
        ev = sim.evolution
        ev._step = 5
        rho = ev._compute_total_density(wfs)
        t_now = 12 * H
        ev.scribe.setup_directories(len(wfs)) if ev.scribe.snapshot_directory is None else None
        calls = defaultdict(int)
        undo = []
        for n in FFTS:
            f = getattr(cp.fft, n)

            def w(*aa, _f=f, _n=n, **k):
                calls[_n] += 1
                return _f(*aa, **k)
            setattr(cp.fft, n, w)
            undo.append((n, f))
        calls.clear()
        t_step = timed(lambda: ev._perform_evolution_step(wfs, rho, 5, False), 10)         # an ordinary step (for scale)
        fft_step = sum(calls.values()) / 11
        calls.clear()
        t_diag = timed(lambda: ev.compute_total_energy(wfs, rho, t_now))
        fft_diag = sum(calls.values()) / 21
        t_kin = timed(lambda: ev.diagnostics._compute_kinetic_energy(wfs))
        t_pot = timed(lambda: ev.diagnostics._compute_potential_energy(wfs, rho))
        vals = ev.diagnostics.compute_energy(wfs, rho)
        t_log = timed(lambda: ev.scribe.log_energy_detailed(t_now, **{k: float(v) for k, v in vals.items()}))

        def sync_log():                       # copy of Evolution_Class._log_energy_synchronised (uncommitted working tree), order 2
            stored = [wf.psi.copy() for wf in wfs]
            try:
                ev._kick_all_wave_functions(wfs, rho, False, True)
                ev.compute_total_energy(wfs, rho, t_now)
            finally:
                for wf, psi in zip(wfs, stored):
                    wf.psi = psi

        calls.clear()
        t_sync = timed(sync_log)
        fft_sync = sum(calls.values()) / 21
        calls.clear()
        t_copy = timed(lambda: [wf.psi.copy() for wf in wfs])
        t_kick = timed(lambda: ev._kick_all_wave_functions([type("W", (), {"psi": wf.psi.copy()})() for wf in wfs], rho, False, True))
        for n, f in undo:
            setattr(cp.fft, n, f)
        print(f"\n=== diag N={N} case={case}: ordinary step {t_step:.2f} ms ({fft_step:.0f} FFT calls)")
        print(f"  compute_total_energy {t_diag:.2f} ms ({fft_diag:.0f} FFT calls): kinetic {t_kin:.2f}, potential {t_pot:.2f}, log write {t_log:.2f}")
        print(f"  synchronised variant (copy + closing half kick + compute_total_energy + restore) {t_sync:.2f} ms ({fft_sync:.0f} FFT calls)")
        extra = t_sync - t_diag
        print(f"  added by the closing kick: {extra:.2f} ms = {100 * extra / t_diag:.0f} % of the old diagnostics cost, "
              f"{100 * extra / t_sync:.0f} % of the new; psi copy {t_copy:.2f} ms, kick on a copy {t_kick:.2f} ms; "
              f"per diagnostics_every=3 step: +{extra / 3:.2f} ms/step vs step {t_step:.2f} ms")
        cleanup(sim)


# ----------------------------------------------------------------------------------------------------------------- snapshot
def mode_snapshot(a):
    cp = cp_()
    import numpy as np
    from schronos.Functions.checkpointing import save_checkpoint
    N = a.N[0]
    for case in a.cases:
        free_gpu()
        sim = build(N, 6, case)
        wfs = evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
        ev = sim.evolution
        sc = ev.scribe
        rho = ev._compute_total_density(wfs)
        ix = ev._density_max_location(rho)
        t_now = 6 * H
        res = {}

        def tm(label, fn, n=3):
            res[label] = timed(fn, n)

        tm("max-density location (argmax.get)", lambda: ev._density_max_location(rho))
        tm("radial profile: grid build + transfer + bincount", lambda: ev.diagnostics.compute_radial_profile(rho, *ix))
        bc, ra = ev.diagnostics.compute_radial_profile(rho, *ix)
        tm("radial profile: csv write", lambda: sc.save_radial_density_profile(bc, ra, t_now))
        tm("psi cp.asnumpy (D2H)", lambda: [cp.asnumpy(wf.psi) for wf in wfs])
        host = [cp.asnumpy(wf.psi) for wf in wfs]
        d = Path(sc.snapshot_directory)
        tm("np.save psi to disk", lambda: [np.save(d / "tmp_prof_psi.npy", h) for h in host])
        tm("save_snapshots (psi + total density)", lambda: sc.save_snapshots(wfs, t_now, total_density=rho, baryon_density=rho))
        tm("rho deposit of baryons for the snapshot", lambda: [b.deposit_to_grid() for b in sim.baryonic_matter])
        sc.save_snapshots(wfs, t_now, total_density=rho)
        pr = cProfile.Profile()
        pr.enable()
        save_checkpoint(simulation=sim, wave_functions=wfs, scribe=sc, current_step=6, current_time=t_now, save_every=1,
                        diagnostics_every=3, wave_snapshot_files=sc.latest_wave_snapshot_files())
        pr.disable()
        tm("save_checkpoint", lambda: save_checkpoint(simulation=sim, wave_functions=wfs, scribe=sc, current_step=6, current_time=t_now,
                                                      save_every=1, diagnostics_every=3,
                                                      wave_snapshot_files=sc.latest_wave_snapshot_files()))
        tm("rotation curves", lambda: ev._compute_and_save_rotation_curves(current_time=t_now, nbins=40, rmax=None, zmax_gas=1.0, zmax_stars=2.0), 2)
        print(f"\n=== snapshot N={N} case={case}: ms per call (median)")
        for k, v in res.items():
            print(f"  {k:55s} {v:9.2f}")
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(14)
        print("  save_checkpoint cProfile (cumulative):\n" + "\n".join(l for l in s.getvalue().splitlines() if l.strip())[:3000], flush=True)
        cleanup(sim)


# ----------------------------------------------------------------------------------------------------------------- experiments
def interp_stacked(self, Fx, Fy, Fz):
    """Candidate: same arithmetic as NBody._interpolate_force_trilinear, but the three components are gathered and combined at once
    (8 gathers of a (3, n) block instead of 24 gathers and ~150 small kernels). Per element the operations are identical."""
    cp = cp_()
    sim = self.simulation
    N = sim.N
    (x0, x1), (y0, y1), (z0, z1) = sim.boundaries[0], sim.boundaries[1], sim.boundaries[2]
    p = self.positions
    r = []
    for d, (lo, hi) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
        pd_ = lo + cp.mod(p[:, d] - lo, hi - lo)
        r.append((pd_ - lo) / (hi - lo) * N)
    ijk0 = [cp.floor(x).astype(cp.int32) for x in r]
    t = [x - i for x, i in zip(r, ijk0)]
    ijk1 = [(i + 1) % N for i in ijk0]
    ijk0 = [i % N for i in ijk0]
    F = getattr(self, "_F_stack_cache", None)
    if F is None or F[0] is not Fx:
        self._F_stack_cache = F = (Fx, cp.stack([Fx, Fy, Fz]))
    G = F[1]
    tx, ty, tz = t

    def g(a, b, c):
        return G[:, ijk0[0] if a == 0 else ijk1[0], ijk0[1] if b == 0 else ijk1[1], ijk0[2] if c == 0 else ijk1[2]]
    c000, c100, c010, c110, c001, c101, c011, c111 = (g(0, 0, 0), g(1, 0, 0), g(0, 1, 0), g(1, 1, 0), g(0, 0, 1), g(1, 0, 1), g(0, 1, 1), g(1, 1, 1))
    c00 = c000 * (1.0 - tx) + c100 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return cp.ascontiguousarray((c0 * (1.0 - tz) + c1 * tz).T)


_FUSED_SRC = r"""
extern "C" __global__ void cic_gather(const double* Fx, const double* Fy, const double* Fz, const int* i0, const int* i1, const int* j0,
    const int* j1, const int* k0, const int* k1, const double* tx, const double* ty, const double* tz, double* out, int n, int N) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  const double* F[3] = {Fx, Fy, Fz};
  double x = tx[p], y = ty[p], z = tz[p];
  long a0 = (long)i0[p] * N, a1 = (long)i1[p] * N;
  for (int c = 0; c < 3; ++c) {
    const double* G = F[c];
    double c000 = G[(a0 + j0[p]) * N + k0[p]], c100 = G[(a1 + j0[p]) * N + k0[p]];
    double c010 = G[(a0 + j1[p]) * N + k0[p]], c110 = G[(a1 + j1[p]) * N + k0[p]];
    double c001 = G[(a0 + j0[p]) * N + k1[p]], c101 = G[(a1 + j0[p]) * N + k1[p]];
    double c011 = G[(a0 + j1[p]) * N + k1[p]], c111 = G[(a1 + j1[p]) * N + k1[p]];
    double c00 = c000 * (1.0 - x) + c100 * x, c01 = c001 * (1.0 - x) + c101 * x;
    double c10 = c010 * (1.0 - x) + c110 * x, c11 = c011 * (1.0 - x) + c111 * x;
    double c0 = c00 * (1.0 - y) + c10 * y, c1 = c01 * (1.0 - y) + c11 * y;
    out[3 * p + c] = c0 * (1.0 - z) + c1 * z;
  }
}
"""
_fused_kernel = None


def interp_fused(self, Fx, Fy, Fz):
    """Candidate: index/weight preparation as before, the 24 gathers + trilinear combination in ONE kernel (compiled with
    --fmad=false so that every multiply and add is rounded separately like the CuPy kernels: bitwise identical expected)."""
    global _fused_kernel
    cp = cp_()
    if _fused_kernel is None:
        _fused_kernel = cp.RawKernel(_FUSED_SRC, "cic_gather", options=("--fmad=false",))
    sim = self.simulation
    N = sim.N
    r = []
    for d in range(3):
        lo, hi = sim.boundaries[d]
        r.append((lo + cp.mod(self.positions[:, d] - lo, hi - lo) - lo) / (hi - lo) * N)
    i0 = [cp.floor(x).astype(cp.int32) for x in r]
    t = [x - i for x, i in zip(r, i0)]
    i1 = [(i + 1) % N for i in i0]
    i0 = [i % N for i in i0]
    n = int(self.positions.shape[0])
    out = cp.empty((n, 3), dtype=cp.float64)
    _fused_kernel(((n + 127) // 128,), (128,), (Fx, Fy, Fz, i0[0], i1[0], i0[1], i1[1], i0[2], i1[2], t[0], t[1], t[2], out, n, N))
    return out


def mode_experiment(a):
    cp = cp_()
    N = a.N[0]
    # E1: stacked CIC interpolation, bitwise check and speed on the real particle set
    for case in ("particles_1e4", "particles_1e5"):
        free_gpu()
        sim = build(N, 8, case)
        b = sim.baryonic_matter[0]
        ev = sim.evolution
        evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
        rho = ev._compute_total_density(sim.wave_functions)
        phi = ev.propagator.compute_gravity_potential(rho)
        Fs = ev.propagator.compute_force_grids_from_potential(phi)
        ref = b._interpolate_force_trilinear(*Fs)
        new = interp_stacked(b, *Fs)
        same = bool(cp.all(ref == new))
        t_ref = timed(lambda: b._interpolate_force_trilinear(*Fs), 30)
        t_new = timed(lambda: interp_stacked(b, *Fs), 30)
        print(f"E1 {case} N={N}: interpolation original {t_ref:.3f} ms, stacked {t_new:.3f} ms, bitwise identical: {same}")
        fz = interp_fused(b, *Fs)
        same2 = bool(cp.all(ref == fz))
        t_fz = timed(lambda: interp_fused(b, *Fs), 30)
        print(f"E1b {case} N={N}: fused kernel {t_fz:.3f} ms, bitwise identical: {same2}, max |diff| {float(cp.abs(ref - fz).max()):.3g}")
        _o = b._interpolate_force_trilinear
        b._interpolate_force_trilinear = lambda *aa, _b=b: interp_fused(_b, *aa)
        p0f = (b.positions.copy(), b.velocities.copy())
        fgs = ev.propagator.compute_force_grids_from_potential(phi)
        b.drift(dt=H, potential_grid=fgs)
        pf = (b.positions.copy(), b.velocities.copy())
        t_drf = timed(lambda: (setattr(b, "positions", p0f[0].copy()), setattr(b, "velocities", p0f[1].copy()), b.drift(dt=H, potential_grid=fgs)), 20)
        del b._interpolate_force_trilinear
        b.positions, b.velocities = p0f[0].copy(), p0f[1].copy()
        b.drift(dt=H, potential_grid=fgs)
        t_dr0 = timed(lambda: (setattr(b, "positions", p0f[0].copy()), setattr(b, "velocities", p0f[1].copy()), b.drift(dt=H, potential_grid=fgs)), 20)
        print(f"E1c {case} drift() original {t_dr0:.2f} ms -> fused interpolation {t_drf:.2f} ms; drift result identical: "
              f"{bool(cp.all(pf[0] == b.positions) and cp.all(pf[1] == b.velocities))}")
        b.positions, b.velocities = p0f
        t_dep = timed(lambda: (b.invalidate_density_cache(), b.deposit_to_grid()), 30)
        print(f"   deposit_to_grid (uncached) {t_dep:.3f} ms; positions wrapped inside drift: 3 mod+set per substep")
        # substep count of one drift window: count interpolation calls
        calls = [0]
        orig = b._interpolate_force_trilinear

        def cnt(*aa, _o=orig):
            calls[0] += 1
            return _o(*aa)
        b._interpolate_force_trilinear = cnt
        fg = ev.propagator.compute_force_grids_from_potential(phi)
        sv = (b.positions.copy(), b.velocities.copy())
        b.drift(dt=H, potential_grid=fg)
        b.positions, b.velocities = sv
        print(f"   one drift window: {calls[0]} interpolation calls (1 for the criteria + 1 per substep)")
        del b._interpolate_force_trilinear
        t_dr = timed(lambda: b.drift(dt=H, potential_grid=fg), 20)
        print(f"   drift() of the particle component {t_dr:.2f} ms")
        b.positions, b.velocities = sv
        # E2: whole drift with the patched interpolation (positions identical?)
        b._interpolate_force_trilinear = lambda *aa, _b=b: interp_stacked(_b, *aa)
        p0 = (b.positions.copy(), b.velocities.copy())
        b.drift(dt=H, potential_grid=fg)
        pa = (b.positions.copy(), b.velocities.copy())
        b.positions, b.velocities = p0
        del b._interpolate_force_trilinear
        b.drift(dt=H, potential_grid=fg)
        print(f"   drift with stacked interpolation: positions identical {bool(cp.all(pa[0] == b.positions))}, "
              f"velocities identical {bool(cp.all(pa[1] == b.velocities))}")
        b._interpolate_force_trilinear = lambda *aa, _b=b: interp_stacked(_b, *aa)
        b.positions, b.velocities = p0
        t_dr2 = timed(lambda: (setattr(b, "positions", p0[0].copy()), b.drift(dt=H, potential_grid=fg)), 20)
        del b._interpolate_force_trilinear
        print(f"   drift() with stacked interpolation {t_dr2:.2f} ms (includes a positions copy)")
        cleanup(sim)
    # E3: sink potential
    for case in ("sink", "sink_smooth"):
        free_gpu()
        sim = build(N, 8, case)
        ev = sim.evolution
        evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
        s = sim.baryonic_matter[0]
        ref = ev._compute_sink_potential_analytic_kspace()
        t0_ = timed(lambda: ev._compute_sink_potential_analytic_kspace(), 30)
        rho = ev._compute_total_density(sim.wave_functions)
        t_po = timed(lambda: ev.propagator.compute_gravity_potential(rho), 30)
        fg = ev.propagator.compute_force_grids_from_potential(ref)
        t_fg = timed(lambda: ev.propagator.compute_force_grids_from_potential(ref), 30)
        t_dr = timed(lambda: s.drift(dt=H, potential_grid=fg), 10)
        calls = [0]
        orig = s._interpolate_force_trilinear

        def cnt(*aa, _o=orig):
            calls[0] += 1
            return _o(*aa)
        s._interpolate_force_trilinear = cnt
        sv = (s.positions.copy(), s.velocities.copy())
        s.drift(dt=H, potential_grid=fg)
        s.positions, s.velocities = sv
        del s._interpolate_force_trilinear
        print(f"E3 {case} N={N}: sink potential k-space {t0_:.3f} ms, Poisson {t_po:.3f} ms, force grids (1 fwd + 3 inv FFT) {t_fg:.3f} ms, "
              f"sink drift() {t_dr:.2f} ms ({calls[0]} force evaluations per window)")
        cleanup(sim)
    # E4: syncs in drift criteria: how much does one tiny sync cost on an idle vs busy stream
    x = cp.ones(10, dtype=cp.float64)
    sync()
    t = []
    for _ in range(200):
        t0 = pc()
        float(x.sum())
        t.append(pc() - t0)
    print(f"E4 float(small reduction) on an idle stream: median {statistics.median(t) * 1e6:.0f} us")
    big = cp.ones((N, N, N), dtype=cp.complex128)
    t = []
    for _ in range(50):
        sync()
        big2 = big * 1.0000001
        t0 = pc()
        float(x.sum())
        t.append(pc() - t0)
    print(f"   same with a queued N^3 kernel in front (includes its remaining runtime): median {statistics.median(t) * 1e6:.0f} us")
    del big, big2


_FULL_SRC = r"""
__device__ void prep(double pos, double lo, double hi, int N, int* i0, int* i1, double* t) {
  double Lb = hi - lo;
  double m = fmod(pos - lo, Lb);
  if (m != 0.0) { if ((Lb < 0) != (m < 0)) m += Lb; } else m = copysign(0.0, Lb);
  double p = lo + m;
  double r = (p - lo) / Lb * N;
  int i = (int)floor(r);
  *t = r - i;
  *i1 = (i + 1) % N;
  *i0 = i % N;
}
extern "C" __global__ void cic_interp_full(const double* Fx, const double* Fy, const double* Fz, const double* pos, const double* lo,
    const double* hi, double* out, int n, int N) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  int a0, a1, b0, b1, c0_, c1_;
  double x, y, z;
  prep(pos[3 * p], lo[0], hi[0], N, &a0, &a1, &x);
  prep(pos[3 * p + 1], lo[1], hi[1], N, &b0, &b1, &y);
  prep(pos[3 * p + 2], lo[2], hi[2], N, &c0_, &c1_, &z);
  const double* F[3] = {Fx, Fy, Fz};
  for (int c = 0; c < 3; ++c) {
    const double* G = F[c];
    double c000 = G[((long)a0 * N + b0) * N + c0_], c100 = G[((long)a1 * N + b0) * N + c0_];
    double c010 = G[((long)a0 * N + b1) * N + c0_], c110 = G[((long)a1 * N + b1) * N + c0_];
    double c001 = G[((long)a0 * N + b0) * N + c1_], c101 = G[((long)a1 * N + b0) * N + c1_];
    double c011 = G[((long)a0 * N + b1) * N + c1_], c111 = G[((long)a1 * N + b1) * N + c1_];
    double e00 = c000 * (1.0 - x) + c100 * x, e01 = c001 * (1.0 - x) + c101 * x;
    double e10 = c010 * (1.0 - x) + c110 * x, e11 = c011 * (1.0 - x) + c111 * x;
    double f0 = e00 * (1.0 - y) + e10 * y, f1 = e01 * (1.0 - y) + e11 * y;
    out[3 * p + c] = f0 * (1.0 - z) + f1 * z;
  }
}
extern "C" __global__ void cic_deposit_full(double* rho, const double* pos, const double* lo, const double* hi, double mass_val, int n, int N) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  int a0, a1, b0, b1, c0_, c1_;
  double x, y, z;
  prep(pos[3 * p], lo[0], hi[0], N, &a0, &a1, &x);
  prep(pos[3 * p + 1], lo[1], hi[1], N, &b0, &b1, &y);
  prep(pos[3 * p + 2], lo[2], hi[2], N, &c0_, &c1_, &z);
  double wx0 = 1.0 - x, wx1 = x, wy0 = 1.0 - y, wy1 = y, wz0 = 1.0 - z, wz1 = z;
  long nn = (long)N * N;
  atomicAdd(&rho[a0 * nn + b0 * N + c0_], mass_val * (wx0 * wy0 * wz0));
  atomicAdd(&rho[a1 * nn + b0 * N + c0_], mass_val * (wx1 * wy0 * wz0));
  atomicAdd(&rho[a0 * nn + b1 * N + c0_], mass_val * (wx0 * wy1 * wz0));
  atomicAdd(&rho[a1 * nn + b1 * N + c0_], mass_val * (wx1 * wy1 * wz0));
  atomicAdd(&rho[a0 * nn + b0 * N + c1_], mass_val * (wx0 * wy0 * wz1));
  atomicAdd(&rho[a1 * nn + b0 * N + c1_], mass_val * (wx1 * wy0 * wz1));
  atomicAdd(&rho[a0 * nn + b1 * N + c1_], mass_val * (wx0 * wy1 * wz1));
  atomicAdd(&rho[a1 * nn + b1 * N + c1_], mass_val * (wx1 * wy1 * wz1));
}
"""
_full_mod = None


def _full(self):
    global _full_mod
    cp = cp_()
    if _full_mod is None:
        _full_mod = cp.RawModule(code=_FULL_SRC, options=("--fmad=false",))
    sim = self.simulation
    return (_full_mod, cp.asarray([b[0] for b in sim.boundaries], dtype=cp.float64), cp.asarray([b[1] for b in sim.boundaries], dtype=cp.float64))


def interp_full(self, Fx, Fy, Fz):
    """Candidate: whole CIC interpolation (wrap, indices, weights, 24 gathers, combination) in one kernel, --fmad=false."""
    cp = cp_()
    mod, lo, hi = _full(self)
    n = int(self.positions.shape[0])
    out = cp.empty((n, 3), dtype=cp.float64)
    mod.get_function("cic_interp_full")(((n + 127) // 128,), (128,), (Fx, Fy, Fz, cp.ascontiguousarray(self.positions), lo, hi, out, n, self.simulation.N))
    return out


def deposit_full(self):
    """Candidate: CIC deposit in one kernel (atomicAdd like cupyx.scatter_add: the summation order is as nondeterministic as before)."""
    cp = cp_()
    if self._density_cache_valid and self._density_cache is not None:
        return self._density_cache
    sim = self.simulation
    mod, lo, hi = _full(self)
    n = int(self.positions.shape[0])
    rho = cp.zeros((sim.N,) * 3, dtype=cp.float64)
    mod.get_function("cic_deposit_full")(((n + 127) // 128,), (128,), (rho, cp.ascontiguousarray(self.positions), lo, hi,
                                                                       float(self.m_particle / sim.dV), n, sim.N))
    self._density_cache, self._density_cache_valid = rho, True
    return rho


def solve_poisson_nosync(self, density, use_external=True):
    """Candidate: solve_poisson with potential_k[0, 0, 0] = 0 instead of the boolean-mask assignment (the mask is True only at k = 0)."""
    cp = cp_()
    if use_external and self.simulation.overwrite_density:
        density = self.simulation.external_density
    density_k = cp.fft.rfftn((density - cp.mean(density)).astype(cp.float64))
    potential_k = (-4 * cp.pi * self.G * density_k) / self._poisson_denominator
    potential_k[0, 0, 0] = 0.0
    return cp.fft.irfftn(potential_k, s=density.shape)


def sink_potential_nosync():
    """Candidate: Evolution._compute_sink_potential_analytic_kspace with ONE host transfer per sink system instead of three, and
    phi_k_total[0, 0, 0] = 0 instead of the boolean mask (built by editing the source text of the original, otherwise identical)."""
    import inspect, re, textwrap
    from schronos.Classes import Evolution_Class as EC
    src = textwrap.dedent(inspect.getsource(EC.Evolution_Class._compute_sink_potential_analytic_kspace))
    pat = re.compile(r"for mbh, mres, pos in zip\(cp\.asnumpy\(sink_sys\.mass_bh\),\s*cp\.asnumpy\(sink_sys\.mass_res\),\s*cp\.asnumpy\(sink_sys\.positions\)\):")
    assert pat.search(src), "pattern of the host transfers not found"
    new = ("_h = cp.asnumpy(cp.concatenate([sink_sys.mass_bh, sink_sys.mass_res, sink_sys.positions.ravel()]))\n"
           "        _n = int(sink_sys.N)\n"
           "        for mbh, mres, pos in zip(_h[:_n], _h[_n:2 * _n], _h[2 * _n:].reshape(_n, 3)):")
    src = pat.sub(lambda m: new, src)
    assert "phi_k_total[mask0] = 0.0 + 0.0j" in src
    src = src.replace("phi_k_total[mask0] = 0.0 + 0.0j", "phi_k_total[0, 0, 0] = 0.0 + 0.0j")
    ns = dict(vars(EC))
    exec(src, ns)
    return ns["_compute_sink_potential_analytic_kspace"]


def np_abs(x):
    import numpy
    return numpy.abs(x)


def run_state(N, case, steps, patches):
    """Run with monkeypatches (class attributes, restored afterwards); returns ms/step (median of un-instrumented steps, diagnostics
    off) and the final psi and particle positions."""
    from schronos.Classes.Nbody_classes.NBody import NBody
    from schronos.Classes.Propagator_Class import Propagator_Class
    from schronos.Classes import Evolution_Class as EC
    targets = {"interp": (NBody, "_interpolate_force_trilinear", interp_full),
               "deposit": (NBody, "deposit_to_grid", deposit_full),
               "poisson": (Propagator_Class, "solve_poisson", solve_poisson_nosync),
               "sinkpot": (EC.Evolution_Class, "_compute_sink_potential_analytic_kspace", None)}
    saved = []
    for key in patches:
        cls, name, fn = targets[key]
        saved.append((cls, name, cls.__dict__[name]))
        setattr(cls, name, sink_potential_nosync() if key == "sinkpot" else fn)
    try:
        sim = build(N, steps, case)
        stamps = step_stamps(sim)
        wfs = evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
        sync()
        iv = [b[1] - a[1] for a, b in zip(stamps, stamps[1:])][6:]
        psi = np_abs(cp_().asnumpy(wfs[0].psi))      # |psi|: the initial global phase of the soliton is random (unseeded)
        pos = [cp_().asnumpy(b.positions) for b in sim.baryonic_matter]
        cleanup(sim)
    finally:
        for cls, name, fn in saved:
            setattr(cls, name, fn)
    return statistics.median(iv) * 1e3, psi, pos


def mode_experiment2(a):
    import numpy as np
    N = a.N[0]
    for case in ("particles_1e5+sink", "sink", "particles_1e4"):
        run_state(N, case, 8, [])
        base = [run_state(N, case, 30, []) for _ in range(2)]
        print(f"\nE5 {case} N={N}: original {base[0][0]:.2f} / {base[1][0]:.2f} ms/step; two original runs differ: |psi| max|d| "
              f"{np.abs(base[0][1] - base[1][1]).max():.3g} (max|psi| {np.abs(base[0][1]).max():.3g}), positions max|d| {max(np.abs(x - y).max() for x, y in zip(base[0][2], base[1][2])):.3g} "
              f"(reference for the nondeterminism of scatter_add)", flush=True)
        for patches in (["interp"], ["interp", "deposit"], ["poisson", "sinkpot"], ["interp", "deposit", "poisson", "sinkpot"]):
            if "sinkpot" in patches and "sink" not in case:
                patches = [x for x in patches if x != "sinkpot"]
            ms, psi, pos = run_state(N, case, 30, patches)
            dpsi = np.abs(psi - base[0][1]).max()
            dpos = max(np.abs(x - y).max() for x, y in zip(pos, base[0][2]))
            print(f"   patches {'+'.join(patches):32s}: {ms:6.2f} ms/step; vs original: |psi| max|d| {dpsi:.3g}, positions max|d| {dpos:.3g}"
                  f"{'  (BITWISE identical)' if dpsi == 0 and dpos == 0 else ''}", flush=True)
    cp = cp_()
    from schronos.Classes.Nbody_classes.NBody import NBody
    sim = build(N, 8, "particles_1e5")
    b = sim.baryonic_matter[0]
    ev = sim.evolution
    evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
    rho = ev._compute_total_density(sim.wave_functions)
    Fs = ev.propagator.compute_force_grids_from_potential(ev.propagator.compute_gravity_potential(rho))
    ref = b._interpolate_force_trilinear(*Fs)
    new = interp_full(b, *Fs)
    print(f"\nE6 interpolation, whole kernel: {timed(lambda: interp_full(b, *Fs), 30):.3f} ms (original {timed(lambda: b._interpolate_force_trilinear(*Fs), 30):.3f}); "
          f"bitwise identical: {bool(cp.all(ref == new))}")
    b.invalidate_density_cache()
    r0 = b.deposit_to_grid().copy()
    b.invalidate_density_cache()
    r1 = deposit_full(b).copy()
    t0_ = timed(lambda: (b.invalidate_density_cache(), NBody.deposit_to_grid(b)), 30)
    t1_ = timed(lambda: (b.invalidate_density_cache(), deposit_full(b)), 30)
    print(f"E6 deposit, whole kernel: {t1_:.3f} ms (original {t0_:.3f}); max |diff| {float(cp.abs(r0 - r1).max()):.3g} of max {float(r0.max()):.3g}; "
          f"total mass ratio {float(r1.sum() / r0.sum()):.15f}")
    pot = ev.propagator
    d0 = pot.solve_poisson(rho)
    d1 = solve_poisson_nosync(pot, rho)
    print(f"E7 solve_poisson: original {timed(lambda: pot.solve_poisson(rho), 50):.3f} ms, without mask sync {timed(lambda: solve_poisson_nosync(pot, rho), 50):.3f} ms, "
          f"bitwise identical: {bool(cp.all(d0 == d1))}")
    cleanup(sim)
    sim = build(N, 8, "sink")
    ev = sim.evolution
    evolve_quiet(sim, save_every=NEVER, diagnostics_every=NEVER)
    f1 = sink_potential_nosync()
    r0 = ev._compute_sink_potential_analytic_kspace()
    r1 = f1(ev)
    print(f"E8 sink potential: original {timed(lambda: ev._compute_sink_potential_analytic_kspace(), 50):.3f} ms, one transfer + no mask {timed(lambda: f1(ev), 50):.3f} ms, "
          f"bitwise identical: {bool(cp.all(r0 == r1))}")
    cleanup(sim)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", required=True)
    p.add_argument("--N", type=int, nargs="+", default=[128])
    p.add_argument("--cases", nargs="+", default=["none", "particles_1e4", "sink", "particles_1e5+sink"])
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--diag", type=int, default=0)
    p.add_argument("--outdir", type=Path, default=ROOT / "tests/ULDM/results/profiling")
    p.add_argument("--tag", default="a100")
    p.add_argument("--file", type=Path)
    a = p.parse_args()
    {"timeline": mode_timeline, "nsys": mode_nsys, "nsys_report": mode_nsys_report, "cprof": mode_cprof, "diag": mode_diag,
     "snapshot": mode_snapshot, "experiment": mode_experiment, "experiment2": mode_experiment2}[a.mode](a)


if __name__ == "__main__":
    main()

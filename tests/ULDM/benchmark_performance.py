"""Performance and scaling measurement of the ULDM solver (pure Schrodinger-Poisson, self-gravity, complex128), with an optional jaxion run.
Measurement script, not a test: no asserts on speed. The solver code is not modified; the per-operation breakdown wraps methods from the
outside (cupy synchronize around every wrapped call, so it measures GPU work per operation but removes the asynchronous overlap).

Ours: one evolve() call (diagnostics every 3 steps = the default of sim.evolve, no snapshots) is timed step by step: the loop already
synchronises with the GPU once per step (the max-density location is read back), so the interval between two entries of
_perform_evolution_step is the full loop iteration (step + density + max location + diagnostics on every 3rd step). The first --warmup
intervals are dropped. Per repeat (= independent build + evolve): median of the steps without diagnostics ("diagnostics off"), median extra
time of the steps with diagnostics, and the mean over all steps (default diagnostics). Reported: median over --repeats.
jaxion: the time per step is a DIFFERENCE of two complete run() calls with S1 and S2 steps (compilation cancels; it is reported separately).

Modes (--mode):
  scaling    time per step vs N, diagnostics off / default (every --diag-every steps)                         [ours]
  breakdown  exclusive time per operation (FFT, Poisson, kick, drift, density, max-location, diagnostics, snapshot)    [ours]
  baryons    added cost of N-body particles (--particles) and one sink (--sink) at the first N                          [ours]
  memory     peak device memory and the OOM limit for the N list (one subprocess per N)                                  [ours]
  jaxion     the same step count in jaxion (run in the jaxion venv; compile time reported separately)                   [jaxion]
  plot       reads the CSVs in --outdir and writes the PNG figures and summary table
Run from the repository root, e.g.:
  python tests/ULDM/benchmark_performance.py --mode scaling --N 32 64 96 128 192 256 --repeats 3
  python tests/ULDM/benchmark_performance.py --mode breakdown --N 128 256
Output (git-ignored): tests/ULDM/results/performance/<mode>_<gpu tag>.csv, *.png
Simulation output folders created by sim.evolve (schronos_output/simulation_*) are removed after every run by this script."""
import argparse, contextlib, io, json, os, shutil, statistics, subprocess, sys, threading, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

M_SOL, M_EV, L, H = 53_090_064.0, 2.5e-22, 20.0, 0.001      # as in stability.py / convergence_N.py (h is irrelevant for timing)
NEVER = 10 ** 9


# ----------------------------------------------------------------------------------------------------------------- helpers
def gpu_tag(engine):
    if engine == "jaxion":
        import jax
        name = jax.devices()[0].device_kind
    else:
        import cupy as cp
        name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    return ("a100" if "A100" in name else "rtx3070" if "3070" in name else name.replace(" ", "_")), name


def write_rows(path, rows):
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def quiet():
    return contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())


def build_ours(N, steps, extra=None):
    """Pure ULDM soliton at rest in the middle of the box, order 2, gravity on; `extra(sim)` adds baryons."""
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_vector_class import Wave_vector_class
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=steps * H, h=H, order_of_evolution=2,
                           use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                          st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                          desired_soliton_mass=M_SOL))
    if extra is not None:
        extra(sim)
    sim.initialize_simulation()          # evolve() does not repeat it; keeps the one-off set-up out of the timed region
    return sim


def timed_evolve(N, steps, diag, save_every=NEVER, extra=None, patch=None):
    """Build (untimed), then time one sim.evolve() call. Returns (seconds, sim). The snapshot folder is deleted."""
    import cupy as cp
    sim = build_ours(N, steps, extra)
    if patch is not None:
        patch(sim)
    cp.cuda.Stream.null.synchronize()
    o, e = quiet()
    t0 = time.perf_counter()
    with o, e:
        sim.evolve(save_every=save_every, diagnostics_every=diag if diag > 0 else NEVER)
    cp.cuda.Stream.null.synchronize()
    dt = time.perf_counter() - t0
    shutil.rmtree(sim.snapshot_directory, ignore_errors=True)
    return dt, sim


def run_intervals(N, steps, diag, extra=None, warmup=6, patch=None):
    """One evolve() with per-step timing (see module docstring). Returns (median ms without diagnostics, median extra ms of a
    diagnostics step, mean ms over all steps, list of intervals as (is_diag, seconds))."""
    import cupy as cp
    stamps = []

    def patch_all(sim):
        orig = sim.evolution._perform_evolution_step

        def timed(wave_functions, total_density, step, save_step):
            cp.cuda.Stream.null.synchronize()
            stamps.append((step, time.perf_counter()))
            return orig(wave_functions, total_density, step, save_step)

        sim.evolution._perform_evolution_step = timed
        if patch is not None:
            patch(sim)

    timed_evolve(N, steps, diag, extra=extra, patch=patch_all)
    iv = [((a[0] + 1) % diag == 0 if diag > 0 else False, b[1] - a[1]) for a, b in zip(stamps, stamps[1:])][warmup:]
    plain = [t for d, t in iv if not d]
    dg = [t for d, t in iv if d]
    m_plain = statistics.median(plain) * 1e3
    m_extra = (statistics.median(dg) * 1e3 - m_plain) if dg else float("nan")
    return m_plain, m_extra, statistics.mean(t for _, t in iv) * 1e3, iv


def free_gpu():
    import gc, cupy as cp
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def nvidia_smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip().replace("\n", " | ")
    except Exception as exc:
        return f"nvidia-smi failed: {exc}"


# ----------------------------------------------------------------------------------------------------------------- scaling
def mode_scaling(a):
    tag, name = gpu_tag("ours")
    print(f"GPU {name}; before run: {nvidia_smi()}", flush=True)
    rows = []
    S = a.steps[1]
    for N in a.N:
        try:
            timed_evolve(N, 3, 0)                                   # warm-up (cuFFT plans, kernels)
            res = []
            for r in range(a.repeats):
                m_plain, m_extra, m_mean, iv = run_intervals(N, S, a.diag_every)
                res.append((m_plain, m_extra, m_mean))
                rows.append(dict(engine="ours", gpu=tag, N=N, rep=r, steps=S, diag_every=a.diag_every, ms_step_nodiag=m_plain,
                                 ms_diag_extra=m_extra, ms_step_default=m_mean, steps_per_s=1e3 / m_plain,
                                 mcell_s=N ** 3 / m_plain / 1e3))
            med = lambda i: statistics.median(x[i] for x in res)
            print(f"N={N}: diagnostics off {med(0):.3f} ms/step ({[round(x[0], 3) for x in res]}); extra per diagnostics call {med(1):.2f} ms; "
                  f"default (every {a.diag_every}) {med(2):.3f} ms/step", flush=True)
        except Exception as exc:                                   # out of memory etc.
            print(f"N={N}: FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            free_gpu()
            break
        free_gpu()
    write_rows(a.outdir / f"scaling_{tag}.csv", rows)
    print(f"after run: {nvidia_smi()}")


# ----------------------------------------------------------------------------------------------------------------- breakdown
class Profiler:
    """Exclusive (self) time per label, with a stack so that nested wrapped calls are not counted twice."""

    def __init__(self):
        self.excl, self.count, self.stack = defaultdict(float), defaultdict(int), []

    def wrap(self, obj, name, label):
        import cupy as cp
        if not hasattr(obj, name):
            return None
        orig = getattr(obj, name)

        def wrapper(*args, **kw):
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            self.stack.append([label if not label.startswith("@") else None, 0.0, label])
            try:
                return orig(*args, **kw)
            finally:
                cp.cuda.Stream.null.synchronize()
                dt = time.perf_counter() - t0
                _, child, lab = self.stack.pop()
                if lab.startswith("@"):                           # leaf label: prefixed by the enclosing wrapped call
                    parent = next((s[2] for s in reversed(self.stack) if not s[2].startswith("@")), "loop")
                    lab = parent + lab[1:]
                self.excl[lab] += dt - child
                self.count[lab] += 1
                if self.stack:
                    self.stack[-1][1] += dt

        setattr(obj, name, wrapper)
        return obj, name, orig


def breakdown_once(N, steps, diag, save_every):
    import cupy as cp
    import schronos.Classes.Evolution_Class as EC
    prof, undo = Profiler(), []

    def patch(sim):
        ev = sim.evolution
        for obj, name, label in [
            (ev, "_kick_all_wave_functions", "kick"), (ev, "_compute_gravity_fields", "gravity_fields"),
            (ev.propagator, "solve_poisson", "poisson"), (ev.propagator, "compute_total_propagator", "kick_exp"),
            (ev, "_drift_all_wave_functions", "drift"), (ev, "_compute_total_density", "density"),
            (ev, "_density_max_location", "max_location"), (ev.scribe, "record_max_location", "max_location_log"),
            (ev, "compute_total_energy", "diagnostics"), (ev, "_compute_and_save_radial_profile", "snapshot_profile"),
            (ev.scribe, "save_snapshots", "snapshot_save"), (ev.scribe, "setup_directories", "setup_final"),
            (ev.scribe, "save_final_state", "setup_final"), (ev, "_finalize_evolution", "setup_final"),
            (EC, "save_checkpoint", "checkpoint"),
            (cp.fft, "fftn", "@.fft"), (cp.fft, "ifftn", "@.fft"), (cp.fft, "rfftn", "@.fft"), (cp.fft, "irfftn", "@.fft")]:
            u = prof.wrap(obj, name, label)
            if u:
                undo.append(u)

    try:
        wall, sim = timed_evolve(N, steps, diag, save_every=save_every, patch=patch)
    finally:
        for obj, name, orig in undo:
            setattr(obj, name, orig)
    return wall, prof


def mode_breakdown(a):
    tag, name = gpu_tag("ours")
    print(f"GPU {name}; before run: {nvidia_smi()}", flush=True)
    S = a.steps[1]
    configs = {"off": (0, NEVER), "diag_default3": (3, NEVER), "diag10": (10, NEVER), "snapshots_every10": (0, 10)}
    rows = []
    for N in a.N:
        timed_evolve(N, 3, 0)
        for cname, (diag, save) in configs.items():
            runs = []
            for r in range(a.repeats):
                wall, prof = breakdown_once(N, S, diag, save)
                runs.append((wall, prof))
            labels = sorted({k for _, p in runs for k in p.excl})
            plain = []                                   # un-instrumented ms/step (mean over all steps incl. diagnostics steps)
            for r in range(a.repeats):
                plain.append(run_intervals(N, S, diag)[2] if save == NEVER else float("nan"))
            wall_med = statistics.median(w for w, _ in runs)
            for lab in labels:
                tot = statistics.median(p.excl.get(lab, 0.0) for _, p in runs)
                cnt = max(p.count.get(lab, 0) for _, p in runs)
                rows.append(dict(gpu=tag, N=N, config=cname, steps=S, label=lab, total_s=tot, calls=cnt,
                                 ms_per_call=tot / max(cnt, 1) * 1e3, ms_per_step=tot / S * 1e3,
                                 wall_instrumented_s=wall_med, plain_ms_step=statistics.median(plain)))
            setup = statistics.median(p.excl.get("setup_final", 0.0) for _, p in runs)
            tracked = sum(statistics.median(p.excl.get(l, 0.0) for _, p in runs) for l in labels)
            print(f"N={N} {cname}: instrumented wall {wall_med:.3f} s for {S} steps, tracked {tracked:.3f} s "
                  f"(set-up/final {setup:.3f} s); plain {statistics.median(plain):.3f} ms/step", flush=True)
            for lab in labels:
                r0 = [x for x in rows if x["N"] == N and x["config"] == cname and x["label"] == lab][-1]
                print(f"    {lab:34s} {r0['ms_per_step']:9.3f} ms/step  ({r0['calls']} calls, {r0['ms_per_call']:.3f} ms/call)", flush=True)
        free_gpu()
    write_rows(a.outdir / f"breakdown_{tag}.csv", rows)
    print(f"after run: {nvidia_smi()}")


# ----------------------------------------------------------------------------------------------------------------- baryons
def make_extra(n_particles, sink):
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
                                      softening_length=1.5 * min(sim.dx), reservoir_tau=0.01, smooth_force=False))
    return extra


def mode_baryons(a):
    tag, name = gpu_tag("ours")
    print(f"GPU {name}; before run: {nvidia_smi()}", flush=True)
    N = a.N[0]
    cases = [("none", 0, False)] + [(f"particles_{n}", n, False) for n in a.particles] + [("sink", 0, True)] \
        + [(f"particles_{max(a.particles)}+sink", max(a.particles), True)]
    rows = []
    for cname, n, sink in cases:
        extra = make_extra(n, sink)
        timed_evolve(N, 3, 0, extra=extra)
        vals = []
        for r in range(a.repeats):
            ms = run_intervals(N, a.steps[1], 0, extra=extra)[0]
            vals.append(ms)
            rows.append(dict(gpu=tag, N=N, case=cname, n_particles=n, sink=sink, rep=r, ms_step=ms))
        print(f"N={N} {cname}: median {statistics.median(vals):.3f} ms/step ({[round(v, 3) for v in vals]})", flush=True)
        free_gpu()
    write_rows(a.outdir / f"baryons_{tag}.csv", rows)


# ----------------------------------------------------------------------------------------------------------------- memory
def mode_memory(a):
    tag, name = gpu_tag("ours")
    rows = []
    for N in a.N:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "_memchild", "--N", str(N), "--outdir", str(a.outdir)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        line = [l for l in res.stdout.splitlines() if l.startswith("MEM ")]
        rec = json.loads(line[-1][4:]) if line else dict(N=N, status="crashed: " + (res.stderr.strip().splitlines() or ["?"])[-1][:150])
        print(rec, flush=True)
        rows.append(dict(gpu=tag, **rec))
    write_rows(a.outdir / f"memory_{tag}.csv", rows)


def mode_memchild(a):
    import cupy as cp
    N = a.N[0]
    peak = [0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            free, total = cp.cuda.runtime.memGetInfo()
            peak[0] = max(peak[0], total - free)
            time.sleep(0.005)

    th = threading.Thread(target=sampler, daemon=True)
    base = cp.cuda.runtime.memGetInfo()
    th.start()
    status = "ok"
    try:
        timed_evolve(N, 3, 3)
    except Exception as exc:
        status = f"OOM ({type(exc).__name__})" if "emory" in type(exc).__name__ + str(exc) else f"error {type(exc).__name__}"
    stop.set()
    th.join()
    print("MEM " + json.dumps(dict(N=N, status=status, peak_device_used_GiB=round(peak[0] / 2 ** 30, 2),
                                   device_total_GiB=round(base[1] / 2 ** 30, 2),
                                   state_array_GiB=round(N ** 3 * 16 / 2 ** 30, 3))))


# ----------------------------------------------------------------------------------------------------------------- jaxion
def mode_jaxion(a):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import jaxion
    import numpy as np
    tag, name = gpu_tag("jaxion")
    print(f"GPU {name}; jax {jax.__version__}; before run: {nvidia_smi()}", flush=True)
    SAFETY = 0.1
    rows = []

    def make(N, nt):
        base = jaxion.Simulation({"domain": {"box_size": L, "resolution_multiplier": N // 32}, "output": {"save": False},
                                  "quantum": {"m_22": M_EV / 1e-22}, "physics": {"gravity": True}})
        dt = SAFETY * float(base.m_per_hbar) / 6.0 * (L / N) ** 2
        sim = jaxion.Simulation({"domain": {"box_size": L, "resolution_multiplier": N // 32}, "time": {"end": nt * dt, "safety_factor": SAFETY},
                                 "output": {"save": False, "num_checkpoints": 1}, "quantum": {"m_22": M_EV / 1e-22},
                                 "physics": {"gravity": True}})
        x = np.linspace(-L / 2, L / 2, N, endpoint=False)
        r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
        psi0 = np.exp(-r2 / (2 * 1.0 ** 2)).astype(np.complex128)
        psi0 *= np.sqrt(1.0e7 / (psi0.real ** 2).sum() / (L / N) ** 3)          # arbitrary smooth blob; timing does not depend on it
        return sim, jnp.asarray(psi0)

    def run(sim, psi0):
        sim.state["psi"] = psi0
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run()
        return time.perf_counter() - t0

    for N in a.N:
        try:
            s1, p1 = make(N, a.steps[0])
            s2, p2 = make(N, a.steps[1])
            n1, n2 = int(s1.nt), int(s2.nt)
            first = run(s1, p1)                                       # first call: compilation + run
            vals, comp = [], []
            for r in range(a.repeats):
                t1, t2 = run(s1, p1), run(s2, p2)
                ms = (t2 - t1) / (n2 - n1)
                vals.append(ms)
                comp.append(t1 - ms * n1)
                rows.append(dict(engine="jaxion", gpu=tag, N=N, rep=r, S1=n1, S2=n2, T1_s=t1, T2_s=t2, ms_step=ms * 1e3,
                                 steps_per_s=1 / ms, mcell_s=N ** 3 / ms / 1e6, first_call_s=first, compile_est_s=comp[-1]))
            stats = jax.devices()[0].memory_stats() or {}
            print(f"jaxion N={N}: median {statistics.median(vals) * 1e3:.3f} ms/step ({[round(v * 1e3, 3) for v in vals]}); first call {first:.2f} s, "
                  f"compile+setup per run ~ {statistics.median(comp):.2f} s; peak mem {stats.get('peak_bytes_in_use', 0) / 2 ** 30:.2f} GiB", flush=True)
            for rr in rows[-a.repeats:]:
                rr["peak_mem_GiB"] = stats.get("peak_bytes_in_use", 0) / 2 ** 30
        except Exception as exc:
            print(f"jaxion N={N}: FAILED {type(exc).__name__}: {str(exc)[:150]}", flush=True)
            break
    write_rows(a.outdir / f"jaxion_{tag}.csv", rows)
    print(f"after run: {nvidia_smi()}")


# ----------------------------------------------------------------------------------------------------------------- plot
def mode_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    out = a.outdir
    med = lambda df, key: df.groupby(key)["ms_step"].median()
    ours, jx = {}, {}
    for f in sorted(out.glob("scaling_*.csv")):
        df = pd.read_csv(f)
        ours[df["gpu"][0]] = df
    for f in sorted(out.glob("jaxion_*.csv")):
        df = pd.read_csv(f)
        jx[df["gpu"][0]] = df
    lines = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for g, df in ours.items():
        for col, lab in [("ms_step_nodiag", "diagnostics off"), ("ms_step_default", "default diagnostics (every 3)")]:
            m = df.groupby("N")[col].median()
            ax[0].loglog(m.index, m.values, "o-", label=f"ours {g}, {lab}")
            lines.append(f"ours {g} {lab}: " + ", ".join(f"N={n}: {v:.3f}" for n, v in m.items()) + " ms/step")
        m = df.groupby("N")["ms_step_nodiag"].median()
        big = m.index.values >= 128
        if big.sum() > 1:
            lines.append(f"  log-log slope of the time per step, N>=128: {np.polyfit(np.log(m.index.values[big]), np.log(m.values[big]), 1)[0]:.2f} (N^3 log N: ~3.2)")
        lines.append(f"  steps/s (diag off): " + ", ".join(f"N={n}: {1e3 / v:.1f}" for n, v in m.items()))
        lines.append(f"  extra per diagnostics call [ms]: " + ", ".join(f"N={n}: {v:.1f}" for n, v in df.groupby("N")["ms_diag_extra"].median().items()))
    for g, df in jx.items():
        m = df.groupby("N")["ms_step"].median()
        ax[0].loglog(m.index, m.values, "s--", label=f"jaxion {g}")
        lines.append(f"jaxion {g}: " + ", ".join(f"N={n}: {v:.3f}" for n, v in m.items()) + " ms/step")
        lines.append("  jaxion compile+set-up per run [s]: " + ", ".join(f"N={n}: {v:.1f}" for n, v in df.groupby("N")["compile_est_s"].median().items()))
    allN = sorted({n for df in list(ours.values()) + list(jx.values()) for n in df["N"]})
    if allN and ours:
        m0 = next(iter(ours.values())).groupby("N")["ms_step_nodiag"].median()
        guide = np.array(allN, float)
        ax[0].loglog(guide, m0.iloc[-1] * guide ** 3 * np.log(guide) / (m0.index[-1] ** 3 * np.log(m0.index[-1])), "k:", label=r"guide $N^3 \log N$")
    ax[0].set(xlabel="N (cells per side)", ylabel="ms per step", title="Time per step, pure ULDM, complex128")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=7)
    for g in ours:
        if g in jx:
            mo, md = ours[g].groupby("N")["ms_step_nodiag"].median(), ours[g].groupby("N")["ms_step_default"].median()
            mj = jx[g].groupby("N")["ms_step"].median()
            common = sorted(set(mo.index) & set(mj.index))
            ax[1].plot(common, [mo[n] / mj[n] for n in common], "o-", label=f"ours / jaxion ({g}, diagnostics off)")
            ax[1].plot(common, [md[n] / mj[n] for n in common], "s--", label=f"ours / jaxion ({g}, default diagnostics)")
            lines.append(f"ratio ours/jaxion {g} (diag off): " + ", ".join(f"N={n}: {mo[n] / mj[n]:.2f}" for n in common))
            lines.append(f"ratio ours/jaxion {g} (default diag): " + ", ".join(f"N={n}: {md[n] / mj[n]:.2f}" for n in common))
    ax[1].axhline(1, color="k", lw=0.5)
    ax[1].set(xlabel="N", ylabel="time per step, ours / jaxion", title="Ratio (> 1: jaxion faster)", xscale="log")
    ax[1].grid(True, alpha=0.3)
    if ax[1].get_legend_handles_labels()[0]:
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "scaling_and_ratio.png", dpi=150)
    for f in sorted(out.glob("baryons_*.csv")):
        d = pd.read_csv(f)
        m = d.groupby("case", sort=False)["ms_step"].median()
        lines.append(f"baryons {d['gpu'][0]} N={d['N'][0]}: " + ", ".join(f"{c}: {v:.2f} ms/step ({v / m.iloc[0]:.2f}x)" for c, v in m.items()))
    for f in sorted(out.glob("memory_*.csv")):
        d = pd.read_csv(f)
        lines.append(f"memory {d['gpu'][0]}: " + ", ".join(f"N={r.N}: {r.status}, peak {r.peak_device_used_GiB} GiB of {r.device_total_GiB}" for r in d.itertuples()))

    for f in sorted(out.glob("breakdown_*.csv")):
        df = pd.read_csv(f)
        g = df["gpu"][0]
        cfgs = [c for c in ["off", "diag_default3"] if c in set(df["config"])]
        Ns = sorted(set(df["N"]))
        fig, ax = plt.subplots(1, len(Ns), figsize=(6 * len(Ns), 5), squeeze=False)
        for j, N in enumerate(Ns):
            labs = sorted(set(df[df["N"] == N]["label"]) - {"setup_final", "snapshot_save", "snapshot_profile", "checkpoint"})
            labs = [l for l in labs if df[(df["N"] == N) & (df["label"] == l)]["ms_per_step"].max() > 0.0]
            bottom = np.zeros(len(cfgs))
            for lab in labs:
                v = np.array([df[(df["N"] == N) & (df["config"] == c) & (df["label"] == lab)]["ms_per_step"].sum() for c in cfgs])
                ax[0, j].bar(cfgs, v, bottom=bottom, label=lab)
                bottom += v
            ax[0, j].set(title=f"N={N}, {g}: exclusive time per step (instrumented)", ylabel="ms per step")
            ax[0, j].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f"breakdown_{g}.png", dpi=150)
        for N in Ns:
            for c in cfgs:
                d = df[(df["N"] == N) & (df["config"] == c) & ~df["label"].isin(["setup_final", "snapshot_save", "snapshot_profile", "checkpoint"])]
                tot = d["ms_per_step"].sum()
                lines.append(f"breakdown {g} N={N} {c}: sum {tot:.2f} ms/step (plain {d['plain_ms_step'].iloc[0]:.2f}); " +
                             ", ".join(f"{r.label} {r.ms_per_step:.2f} ({100 * r.ms_per_step / tot:.0f}%)" for r in d.sort_values("ms_per_step", ascending=False).itertuples()))
            d = df[(df["N"] == N) & (df["config"] == "snapshots_every10") & df["label"].isin(["snapshot_save", "snapshot_profile", "checkpoint"])]
            lines.append(f"snapshot event {g} N={N}: " + ", ".join(f"{r.label} {r.ms_per_call:.1f} ms/call" for r in d.itertuples()))
    (out / "summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", required=True, choices=["scaling", "breakdown", "baryons", "memory", "_memchild", "jaxion", "plot"])
    p.add_argument("--N", type=int, nargs="+", default=[32, 64, 96, 128, 192, 256])
    p.add_argument("--steps", type=int, nargs=2, default=[20, 100], metavar=("S1", "S2"),
                   help="ours: S2 = steps of every evolve (S1 unused); jaxion: two step counts, time per step = difference")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--diag-every", type=int, default=3, help="diagnostics_every of the scaling run (3 = default of sim.evolve)")
    p.add_argument("--particles", type=int, nargs="+", default=[10_000, 100_000])
    p.add_argument("--outdir", type=Path, default=ROOT / "tests/ULDM/results/performance")
    a = p.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    {"scaling": mode_scaling, "breakdown": mode_breakdown, "baryons": mode_baryons, "memory": mode_memory, "_memchild": mode_memchild,
     "jaxion": mode_jaxion, "plot": mode_plot}[a.mode](a)


if __name__ == "__main__":
    main()

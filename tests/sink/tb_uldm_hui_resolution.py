"""T-B resolution study (measurement, NOT part of run_all): is the ULDM absorption of SinkNBody ("area", "hui") independent of the grid
resolution N and of the kernel choice?  Two modes.

  wave     Uniform background, gravity OFF, sink at rest. The closed-form truth is the point-absorber rate of Hui et al. (2016, Eq. 55):
               Mdot = K0 S(xi) rho,  K0 = 16 pi (G M)^2 / c^3,  xi = 2 pi G M / (hbar_tilde v),  S = xi / (1 - exp(-xi)),
           (S = 1 for "area"), valid for a point absorber in an infinite plane wave of density rho and speed v.
             plane    psi = sqrt(rho0) exp(i k x): rho_W = rho0 for any kernel, so N and the kernel must not matter (checks the code).
             standing psi = sqrt(2 rho0) cos(k x): the density has structure on the de Broglie scale. A point absorber would give
                      a rate that depends on the position (node/antinode); the truth for a kernel much wider than the wavelength is
                      the lambda-averaged rate K0 S(xi) rho0 with v = hbar_tilde k. Shows which kernel widths sigma k are allowed.
           Only the FIRST accrete_from_uldm call is used (rate = dM / dt, psi still undepleted); the cross-section scale is set per run
           so that the peak removed fraction per call is 1e-3 (the scale multiplies K0 and nothing else; the result is divided by it).
  soliton  Dressed soliton + central BH (gravity ON, sink at rest), the pilot setup of tb_uldm_closure_vs_resolved.py: the same
           physical state at N = 32..256 (profile of the N_ref = 128 softening), several kernels, rate = gain / (psi0 sum dt)
           relative to the N_max value of the same (model, kernel).

Results (CSV + PNG) go to tests/sink/results/tb/. Only sanity asserts (finite numbers); a failed case is marked and the rest runs.
Run:  python tests/sink/tb_uldm_hui_resolution.py wave [--n 32 64 128 256]
      python tests/sink/tb_uldm_hui_resolution.py soliton [--n 32 64 128 256] [--xi 0.3 1 3] [--steps 10]"""

from pathlib import Path
import sys
import io
import contextlib
import csv
import shutil
import tempfile
import time
import argparse
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, hui_enhancement
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function

OUT_DIR = HERE / "results" / "tb"
RHO0, HALF_BOX, M_S = 1.0e4, 1.0, 2.5e-22          # [Msun/kpc^3], half box [kpc], boson mass [eV]
MODE_K = 3                                           # wave number of the background: k = 2 pi MODE_K / L, lambda = L / 3 (L = 2 HALF_BOX)
PEAK_FRACTION = 1.0e-3                               # peak removed fraction of one call (sets the cross-section scale)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def new_sim(N, h, steps, gravity=False, half=HALF_BOX):
    with quiet():
        return Simulation_Class(dim=3, boundaries=[(-half, half)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=2,
                                use_gravity=gravity, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, m_s=M_S)


def constants():
    sim = new_sim(16, 1.0e-6, 1)
    return float(sim.G), float(sim.c), float(sim.h_bar_tilde)


# ---------------------------------------------------------------------------------------------------------------- wave mode
def run_wave(N, model, kind, xi, sigma, x0, dt, G, c, hbar):
    """First-call rate of a sink at rest at x0 [kpc] (y0, z0 fixed, off-grid) in a plane / standing wave, relative to K0 S(xi) rho0."""
    L = 2.0 * HALF_BOX
    k = 2.0 * np.pi * MODE_K / L
    v = hbar * k
    M = xi * hbar * v / (2.0 * np.pi * G)
    k0 = 16.0 * np.pi * G ** 2 * M ** 2 / c ** 3
    s_true = hui_enhancement(xi) if model == "hui" else 1.0
    scale = PEAK_FRACTION / (k0 * s_true * (2.0 * np.pi * sigma ** 2) ** -1.5 * dt)      # S_eff ~ S_true is only a rough guide here
    sim = new_sim(N, dt, 2)
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    with quiet():
        wf = Wave_function(sim, packet_type="blank", means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    x = cp.asarray(sim.grids[0])
    amp = np.sqrt(RHO0) * (1.0 if kind == "plane" else np.sqrt(2.0))
    wf.psi = (amp * (cp.exp(1j * k * x) if kind == "plane" else cp.cos(k * x))).astype(cp.complex128)
    sim.wave_functions.append(wf)
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M], initial_positions=[[x0, 0.1234 * L / N, -0.3141 * L / N]],
                     initial_velocities=[[0.0, 0.0, 0.0]])
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = model, scale, sigma
    sim.add_baryons(sink)
    with quiet():
        sim.initialize_simulation()
    calls, err = [], None
    original = SinkNBody.accrete_from_uldm

    def spy(self, wave_functions, dt):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out = original(self, wave_functions, dt)
        except ValueError as e:
            calls.append((dt, float("nan")))
            raise
        calls.append((dt, self.uldm_last_report["dM"]))
        return out

    SinkNBody.accrete_from_uldm = spy
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    except ValueError as e:
        err = str(e)[:60]
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    del sim, sink, wf
    cp.get_default_memory_pool().free_all_blocks()
    if err or not calls:
        return float("nan"), err or "no call"
    dm, d = calls[0][1], calls[0][0]
    return dm / (d * scale * k0 * s_true * RHO0), ""


def main_wave(args):
    G, c, hbar = constants()
    L = 2.0 * HALF_BOX
    k = 2.0 * np.pi * MODE_K / L
    lam = 2.0 * np.pi / k
    dt = 0.9 * 2.0 / (3.0 * np.pi) * (L / max(args.n)) ** 2 / hbar
    print(f"hbar_tilde {hbar:.4g}, v = hbar k = {hbar * k:.4g} kpc/Gyr, lambda = {lam:.4f} kpc, 1/k = {1 / k:.4f} kpc, dt = {dt:.3e} Gyr")
    rows = []
    # kernel definitions: name -> sigma(N) in kpc
    kernels = {"2dx": lambda N: 2.0 * L / N, "0.5/k": lambda N: 0.5 / k, "1/k": lambda N: 1.0 / k, "2/k": lambda N: 2.0 / k}
    x0s = [f * lam / 4.0 for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]       # antinode (0) ... node (lambda/4) ... antinode
    if args.npos < 10:
        x0s = [x0s[int(round(i * 9.0 / (args.npos - 1)))] for i in range(args.npos)]
    for kind in args.kinds:
        for xi in args.xi:
            for model in ("area", "hui"):
                for kn, sf in kernels.items():
                    for N in args.n:
                        sigma = sf(N)
                        if sigma < 0.5 * L / N:
                            continue
                        vals = []
                        t0 = time.time()
                        for x0 in (x0s if kind == "standing" else x0s[:3]):
                            r, e = run_wave(N, model, kind, xi, sigma, x0, dt, G, c, hbar)
                            vals.append(r)
                            rows.append(dict(kind=kind, xi=xi, model=model, kernel=kn, N=N, sigma_over_dx=sigma * N / L, sigma_k=sigma * k,
                                             x0_over_quarter_lambda=x0 / (lam / 4.0), ratio=r, error=e))
                        v = np.array(vals)
                        ok = np.isfinite(v)
                        print(f"{kind:8s} xi={xi:<4g} {model:4s} kernel {kn:5s} N={N:3d} sigma/dx {sigma * N / L:5.2f} sigma*k {sigma * k:5.2f}: "
                              f"mean {np.nanmean(v) if ok.any() else float('nan'):.4f} min {np.nanmin(v) if ok.any() else float('nan'):.4f} "
                              f"max {np.nanmax(v) if ok.any() else float('nan'):.4f} failed {int((~ok).sum())}/{len(v)}  ({time.time() - t0:.0f} s)", flush=True)
    write_csv(rows, OUT_DIR / f"tb_wave{args.tag}.csv")
    plot_wave(rows, OUT_DIR / f"tb_wave{args.tag}.png")


def plot_wave(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    standing = [r for r in rows if r["kind"] == "standing"]
    if not standing:
        return
    xis = sorted({r["xi"] for r in standing})
    fig, axes = plt.subplots(len(xis), 2, figsize=(11, 3.2 * len(xis)), squeeze=False)
    for i, xi in enumerate(xis):
        for j, model in enumerate(("area", "hui")):
            ax = axes[i][j]
            for kn in sorted({r["kernel"] for r in standing}):
                for N in sorted({r["N"] for r in standing}):
                    sel = [r for r in standing if r["xi"] == xi and r["model"] == model and r["kernel"] == kn and r["N"] == N and np.isfinite(r["ratio"])]
                    if sel:
                        ax.plot([r["x0_over_quarter_lambda"] for r in sel], [r["ratio"] for r in sel], marker=".", label=f"{kn} N={N}")
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_title(f"standing wave, xi={xi:g}, {model}")
            ax.set_xlabel("sink position [lambda/4] (0 = antinode, 1 = node)")
            ax.set_ylabel("rate / (K0 S(xi) rho0)")
            ax.set_yscale("log")
            if i == 0 and j == 1:
                ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("written", path)


# ------------------------------------------------------------------------------------------------------------ soliton mode
def main_soliton(args):
    from schronos import DressedSoliton as ds
    import tb_uldm_closure_vs_resolved as pilot
    m_sol = pilot.M_SOL_UNSCALED * args.lam
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_res_"))
    rows = []
    try:
        for xi_t in args.xi:
            st = pilot.build_state(xi_t, m_sol, args.n_ref)
            print(f"\n=== xi target {xi_t}: xi {st['xi']:.3f}, a_B/r_c {st['a_b'] / st['r_c']:.3f}, r_c {st['r_c']:.4e}, box {st['box']:.4e}, "
                  f"sigma_ref {st['sigma']:.4e} (= {st['sigma'] / st['r_c']:.3f} r_c)", flush=True)
            f = tmp / f"p_{xi_t}.dat"
            ds.write_profile(f, st["sol"])
            st["profile_sol"] = {str(f): st["sol"]}
            kernels = {"soft": None, "2dx": None, "0.25rc": 0.25 * st["r_c"], "0.5rc": 0.5 * st["r_c"]}      # None: set per N below
            for model in ("area", "hui"):
                for kn, sig in kernels.items():
                    for N in args.n:
                        dx = st["box"] / N
                        eps = max(st["sigma"], 2.0 * dx)                        # BH softening (resolved), as the pilot
                        sigma = eps if kn == "soft" else (2.0 * dx if kn == "2dx" else sig)
                        if sigma < 0.5 * dx:
                            continue
                        t0 = time.time()
                        try:
                            r = soliton_case(pilot, st, str(f), N, model, eps, sigma, args.steps)
                        except Exception as e:
                            print(f"  xi={xi_t} {model} {kn} N={N}: FAILED {e!r}", flush=True)
                            cp.get_default_memory_pool().free_all_blocks()
                            continue
                        r.update(xi_target=xi_t, xi=st["xi"], kernel=kn, sigma_over_rc=sigma / st["r_c"], sigma_over_dx=sigma / dx, eps_over_dx=eps / dx)
                        rows.append(r)
                        print(f"  xi={xi_t} {model:4s} kernel {kn:6s} N={N:3d} sigma/dx {sigma / dx:5.2f} rate {r['rate']:.5e} stat {r['stationarity']:.1e} "
                              f"unres {r['unresolved']:.0e} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for r in rows:      # ratio to the largest N of the same (xi, model, kernel)
        ref = [q for q in rows if q["xi_target"] == r["xi_target"] and q["model"] == r["model"] and q["kernel"] == r["kernel"]]
        top = max(ref, key=lambda q: q["N"])
        r["rate_over_Nmax"] = r["rate"] / top["rate"]
    print("\nxi   model kernel   N   sigma/rc sigma/dx  rate/rate(Nmax)  stationarity")
    for r in rows:
        print(f"{r['xi_target']:<4g} {r['model']:5s} {r['kernel']:6s} {r['N']:4d} {r['sigma_over_rc']:7.3f} {r['sigma_over_dx']:7.2f} {r['rate_over_Nmax']:12.4f} {r['stationarity']:11.2e}")
    write_csv(rows, OUT_DIR / f"tb_soliton{args.tag}.csv")
    plot_soliton(rows, OUT_DIR / f"tb_soliton{args.tag}.png")


def soliton_case(pilot, st, profile, N, model, eps, sigma, steps):
    """Pilot run_case with the kernel sigma decoupled from the BH softening eps."""
    sol = st["profile_sol"][profile]
    dt, _, _ = pilot.choose_dt(st, sol, N, eps)
    half = 0.5 * st["box"]
    from schronos.Classes.Wave_vector_class import Wave_vector_class
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-half, half)] * 3, N=N, total_time=steps * dt, h=dt, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, m_s=M_S)
        sim.add_wave_vector(Wave_vector_class(packet_type=profile, means=[0, 0, 0], st_deviations=[0.5] * 3, simulation=sim, mass=1,
                                              omega=1, momenta=[0, 0.0, 0], spin=0, desired_soliton_mass=sol["mass"]))
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[st["m_bh"]], initial_positions=[[0.0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=eps)
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = model, 1.0, sigma
    sim.add_baryons(sink)
    with quiet():
        sim.initialize_simulation()
    wf = sim.wave_functions[0]
    wf.psi = cp.asarray(wf.psi).astype(cp.complex128)
    psi0 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    calls = []
    original = SinkNBody.accrete_from_uldm

    def spy(self, wave_functions, dt):
        rho_max = float(cp.max(cp.abs(wf.psi) ** 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = original(self, wave_functions, dt)
        calls.append((dt, rho_max, self.uldm_last_report["unresolved_mass_fraction"]))
        return out

    SinkNBody.accrete_from_uldm = spy
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    gain = (float(sink.mass_bh[0]) - st["m_bh"]) + float(sink.mass_bh_pending[0])
    dt_sum = sum(cc[0] for cc in calls)
    rho_max = np.array([cc[1] for cc in calls])
    out = dict(model=model, N=N, dt=dt, steps=len(calls), gain=gain, rate=gain / (psi0 * dt_sum),
               unresolved=max(cc[2] for cc in calls), stationarity=float(np.max(np.abs(rho_max / rho_max[0] - 1.0))))
    if not np.isfinite(out["rate"]):
        raise RuntimeError("non-finite rate")
    del sim, sink, wf
    cp.get_default_memory_pool().free_all_blocks()
    return out


def plot_soliton(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xis = sorted({r["xi_target"] for r in rows})
    fig, axes = plt.subplots(len(xis), 2, figsize=(10, 3.2 * len(xis)), squeeze=False)
    for i, xi in enumerate(xis):
        for j, model in enumerate(("area", "hui")):
            ax = axes[i][j]
            for kn in sorted({r["kernel"] for r in rows}):
                sel = sorted([r for r in rows if r["xi_target"] == xi and r["model"] == model and r["kernel"] == kn], key=lambda r: r["N"])
                if sel:
                    ax.plot([r["N"] for r in sel], [r["rate_over_Nmax"] for r in sel], marker="o", label=kn)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_xscale("log", base=2)
            ax.set_title(f"soliton + BH, xi={xi:g}, {model}")
            ax.set_xlabel("N")
            ax.set_ylabel("rate / rate(N_max)")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("written", path)


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("written", path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("wave")
    w.add_argument("--n", type=int, nargs="+", default=[32, 64, 128, 256])
    w.add_argument("--xi", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    w.add_argument("--kinds", nargs="+", default=["plane", "standing"], choices=["plane", "standing"])
    w.add_argument("--npos", type=int, default=10, help="number of sink positions along lambda/4 (<= 10)")
    w.add_argument("--tag", default="")
    s = sub.add_parser("soliton")
    s.add_argument("--n", type=int, nargs="+", default=[32, 64, 128, 256])
    s.add_argument("--n-ref", type=int, default=128)
    s.add_argument("--xi", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--lam", type=float, default=1.0e3)
    s.add_argument("--tag", default="")
    args = p.parse_args()
    (main_wave if args.mode == "wave" else main_soliton)(args)


if __name__ == "__main__":
    main()

"""T-B pilot (measurement, NOT part of run_all): ULDM absorption closures ("area", "hui") at LOW resolution against a HIGH-resolution
REFERENCE in which the black hole is resolved, for a soliton with a central BH (gravity ON, sink at rest at the centre).

For every target xi = 2 pi r_c / a_B (a_B = hbar_tilde^2 / (G M_bh), r_c = half-mass radius of the dressed soliton) the dressed ground
state is built with DressedSoliton.solve_physical (1D shooting, Gaussian BH of width eps = softening_bh = kernel sigma) and loaded
into the reference grid (N_ref) and into the low-resolution grids (N = 32, 64). rate = gain / (M_sol sum dt) with the compensated
gain (mass_bh - M + mass_bh_pending). Output: a table with rate / rate_ref(area, N_ref) and the stationarity of the density.
No physics assertions: only sanity (finite, psi loss = gain to 1e-3, stationarity < 5e-2); a failed case is marked and the rest runs.

Scaling LAM (x -> x / LAM, M -> M LAM, t -> t / LAM^2) as in test_sink_uldm_soliton_absorption.py: the physical K0 = 16 pi (G M)^2 / c^3
is tiny, so the removed fraction would be below the float64 resolution of psi. The cross-section scale stays 1.

Time step: dt = min(dt_phase, dt_kin), dt_phase = 0.05 hbar_tilde / V_max with V_max = hbar_tilde^2 |U_sol(0)| + G M_bh sqrt(2/pi) / eps
(the largest potential phase per step, the rule of the time-step stability rules (see the documentation) with limit 0.05 instead of 0.1), dt_kin = 0.9 * 2/(3 pi) dx^2 / hbar_tilde
(the Schroedinger stability limit of the time-step stability rules (see the documentation)). The same rule is applied to every run with its own dx and eps.
Run:  python tests/sink/tb_uldm_closure_vs_resolved.py [--n-ref 128] [--xi 0.3 1 10] [--steps 20] [--lam 1e3] [--convergence] [--out t.csv]"""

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

import cupy as cp
import numpy as np

from schronos import DressedSoliton as ds
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

M_S = 2.5e-22                      # boson mass [eV]
M_SOL_UNSCALED = 53090072.0        # soliton mass [Msun] before the scaling LAM (as in the T-A test)
BOX_IN_RC = 8.0                    # full box in units of r_c
PHASE_MAX, TOL_MASS, TOL_STAT = 0.05, 1.0e-3, 5.0e-2


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def half_mass_radius(sol):
    r, y = sol["r"], sol["phi"]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] ** 2 * r[1:] ** 2 + y[:-1] ** 2 * r[:-1] ** 2) * np.diff(r))])
    return float(np.interp(0.5 * cum[-1], cum, r))


def build_state(xi_target, m_sol, n_ref):
    """Dressed soliton with the requested xi: M_bh, box, eps (= sigma) and the profile for the reference grid. Fixed-point iteration
    on r_c (the BH shrinks the soliton). eps = sigma = max(2 dx_ref, min(a_B / 3, 0.1 r_c))."""
    ht = ds.hbar_tilde(M_S)
    r_c = half_mass_radius(ds.solve_physical(M_S, 0.0, m_sol, 0.0))
    for _ in range(4):
        m_bh = xi_target * ht ** 2 / (2.0 * np.pi * r_c * ds.G)
        a_b = ht ** 2 / (ds.G * m_bh)
        box = BOX_IN_RC * r_c
        sigma = max(2.0 * box / n_ref, min(a_b / 3.0, 0.1 * r_c))        # 2 dx_ref
        sol = ds.solve_physical(M_S, m_bh, m_sol, sigma)
        r_new = half_mass_radius(sol)
        done = abs(r_new / r_c - 1.0) < 0.02
        r_c = r_new
        if done:
            break
    xi = 2.0 * np.pi * r_c * ds.G * m_bh / ht ** 2
    return dict(sol=sol, m_bh=m_bh, box=box, sigma=sigma, r_c=r_c, a_b=ht ** 2 / (ds.G * m_bh), xi=xi, xi_target=xi_target, ht=ht, m_sol=m_sol)


def choose_dt(st, sol, N, eps):
    dx = st["box"] / N
    v_max = st["ht"] ** 2 * abs(sol["U"][0]) + ds.G * st["m_bh"] * np.sqrt(2.0 / np.pi) / eps
    dt_phase = PHASE_MAX * st["ht"] / v_max
    dt_kin = 0.9 * 2.0 / (3.0 * np.pi) * dx ** 2 / st["ht"]
    return min(dt_phase, dt_kin), dt_phase, dt_kin


def run_case(st, profile, N, model, eps, steps):
    """One run; returns a dict. profile: path of the dressed soliton file; eps: BH softening = kernel sigma of this run."""
    sol = st["profile_sol"][profile]
    dt, dt_phase, dt_kin = choose_dt(st, sol, N, eps)
    half = 0.5 * st["box"]
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-half, half)] * 3, N=N, total_time=steps * dt, h=dt, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, m_s=M_S)
        sim.add_wave_vector(Wave_vector_class(packet_type=profile, means=[0, 0, 0], st_deviations=[0.5] * 3, simulation=sim, mass=1,
                                              omega=1, momenta=[0, 0.0, 0], spin=0, desired_soliton_mass=sol["mass"]))
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[st["m_bh"]], initial_positions=[[0.0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=eps)
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = model, 1.0, eps
    sim.add_baryons(sink)
    with quiet():
        sim.initialize_simulation()
    wf = sim.wave_functions[0]
    wf.psi = cp.asarray(wf.psi).astype(cp.complex128)
    centre = tuple(n // 2 for n in wf.psi.shape)
    psi0 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    rho_c0 = float(cp.abs(wf.psi[centre]) ** 2)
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
    t0 = time.time()
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    gain = (float(sink.mass_bh[0]) - st["m_bh"]) + float(sink.mass_bh_pending[0])      # compensated
    psi1 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    dt_sum = sum(c[0] for c in calls)
    rho_max = np.array([c[1] for c in calls])
    out = dict(xi=st["xi"], N=N, model=model, eps=eps, dx=float(sim.dx[0]), dt=dt, dt_phase=dt_phase, dt_kin=dt_kin, steps=len(calls),
               psi0=psi0, gain=gain, psi_loss=psi0 - psi1, dt_sum=dt_sum, rate=gain / (psi0 * dt_sum),
               unresolved=max(c[2] for c in calls), seconds=time.time() - t0,
               central_change=abs(float(cp.abs(wf.psi[centre]) ** 2) / rho_c0 - 1.0),
               stationarity=float(np.max(np.abs(rho_max / rho_max[0] - 1.0))))
    del sim, sink, wf
    cp.get_default_memory_pool().free_all_blocks()
    return out


def sanity(r):
    bad = []
    if not all(np.isfinite([r["gain"], r["rate"], r["psi_loss"]])):
        bad.append("non-finite")
    elif abs(r["psi_loss"] - r["gain"]) > TOL_MASS * abs(r["gain"]) + 1.0e-14 * r["psi0"]:
        bad.append("psi loss != gain")
    if not r["stationarity"] < TOL_STAT:
        bad.append(f"stationarity {r['stationarity']:.1e} > {TOL_STAT}")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-ref", type=int, default=128, help="reference resolution (default 128)")
    p.add_argument("--n-low", type=int, nargs="+", default=[32, 64], help="low resolutions")
    p.add_argument("--xi", type=float, nargs="+", default=[0.3, 1.0, 10.0], help="target xi = 2 pi r_c / a_B")
    p.add_argument("--lam", type=float, default=1.0e3, help="SP scaling (see the docstring)")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--convergence", action="store_true", help="also run the reference (area) at N_ref / 2")
    p.add_argument("--lowres-state", choices=["ref", "own"], default="ref",
                   help="ref: load the profile of the reference eps (same physical state); own: profile built with the low-res eps")
    p.add_argument("--out", default=None, help="CSV file (default: print only)")
    args = p.parse_args()

    m_sol = M_SOL_UNSCALED * args.lam
    tmp = Path(tempfile.mkdtemp(prefix="tb_dressed_"))
    rows = []
    try:
        for xi_t in args.xi:
            try:
                st = build_state(xi_t, m_sol, args.n_ref)
            except Exception as e:
                print(f"xi_target {xi_t}: dressed soliton failed: {e!r}")
                continue
            print(f"\n=== xi target {xi_t}: actual xi {st['xi']:.3f}, a_B/r_c {st['a_b'] / st['r_c']:.3f}, M_bh/M_sol {st['m_bh'] / m_sol:.3e}, "
                  f"r_c {st['r_c']:.4e} kpc, box {st['box']:.4e} kpc, eps = sigma_ref {st['sigma']:.4e} kpc (a_B/3 = {st['a_b'] / 3:.4e})")
            if st["sigma"] > st["a_b"] / 3.0:
                print("  WARNING: sigma_ref > a_B / 3 (N_ref too small for this xi): the reference does not resolve the BH")
            st["profile_sol"] = {}
            profiles = {}

            def profile_for(eps):
                if eps not in profiles:
                    s = st["sol"] if eps == st["sigma"] else ds.solve_physical(M_S, st["m_bh"], m_sol, eps)
                    f = tmp / f"p_{len(profiles)}.dat"
                    ds.write_profile(f, s)
                    profiles[eps] = str(f)
                    st["profile_sol"][str(f)] = s
                return profiles[eps]

            cases = [(args.n_ref, "area", "ref"), (args.n_ref, "hui", "ref")]
            if args.convergence:
                cases.append((args.n_ref // 2, "area", "ref-half"))
            cases += [(n, m, "low") for n in args.n_low for m in ("area", "hui")]
            ref_rate = None
            for N, model, kind in cases:
                dx = st["box"] / N
                eps = st["sigma"]
                note = ""
                if eps < dx:
                    eps = 2.0 * dx
                    note = f"sigma {st['sigma']:.3e} < 1 dx: UNRESOLVED, using 2 dx"
                prof = profile_for(st["sigma"] if args.lowres_state == "ref" else eps)
                est = 2.5e-7 * N ** 3 * args.steps
                print(f"  case xi={st['xi']:.3g} N={N} {model} ({kind}): sigma/dx {eps / dx:.2f}, estimate ~{est:.0f} s (rough, uncalibrated) {note}", flush=True)
                try:
                    r = run_case(st, prof, N, model, eps, args.steps)
                except Exception as e:
                    print(f"    FAILED: {e!r}")
                    cp.get_default_memory_pool().free_all_blocks()
                    continue
                r.update(kind=kind, note=note, xi_target=xi_t, bad="; ".join(sanity(r)))
                if kind == "ref" and model == "area":
                    ref_rate = r["rate"]
                r["rel"] = r["rate"] / ref_rate if ref_rate else float("nan")
                rows.append(r)
                print(f"    rate {r['rate']:.6e} /Gyr, rate/rate_ref(area,N_ref) {r['rel']:.4f}, stationarity {r['stationarity']:.2e}, "
                      f"central change {r['central_change']:.2e}, dt {r['dt']:.3e} (phase {r['dt_phase']:.2e}, kin {r['dt_kin']:.2e}), "
                      f"unresolved {r['unresolved']:.1e}, {r['seconds']:.0f} s" + (f"  SANITY: {r['bad']}" if r["bad"] else ""), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nxi(actual)  N    kind      model  sigma/dx  rate[1/Gyr]    rate/rate_ref  stationarity  status")
    for r in rows:
        print(f"{r['xi']:9.3f} {r['N']:4d}  {r['kind']:8s}  {r['model']:5s}  {r['eps'] / r['dx']:7.2f}  {r['rate']:.6e}  {r['rel']:12.4f}  "
              f"{r['stationarity']:11.2e}  {r['bad'] or 'ok'}{' (' + r['note'] + ')' if r['note'] else ''}")
    if args.out and rows:
        keys = list(rows[0].keys())
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("written", args.out)


if __name__ == "__main__":
    main()

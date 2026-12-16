"""T-B follow-up (measurement, NOT part of run_all): energy bookkeeping of the ULDM absorption + reservoir drain protocol, the proposed
physical kernel rule, and the double counting of focusing. Setup: dressed soliton + central BH (gravity ON, sink at rest), the pilot
state of tb_uldm_closure_vs_resolved.py (profile of the N_ref = 128 softening loaded at every N), a SHORT run of fixed physical length T
(= STEPS256 steps of the N = 256 time step; fewer steps at lower N).

Modes
  energy   per (xi, N, kernel, drain mode): absorbed mass dM, dissipated energy of the ULDM ledger, drift of E_cons = K + W + U_iso + E_diss
           (logged energies, evolution._log_energy_synchronised) minus the drift of a baseline run WITHOUT absorption (cross-section scale 0),
           and, for N <= 128, the per-event audit (sim.audit_energy_events: sum of dE_mech + dE_ledger over the reservoir_drain events and
           over the "between_events" rows). Normalisations: dM Phi0 (Phi0 = hbar^2 |U_sol(0)|, depth of the soliton + BH potential at the
           centre) and |W| at t = 0.
  dcount   rate at fixed sigma (hui and area) over sigma / r_c, with r_B = G M / v^2, to see whether the focusing is counted twice (in the
           resolved density and in S(xi)).

Kernel sigma rules (kernels)
  2dx      2 grid spacings (current "hui" default)
  0.5rc    0.5 r_c (fixed physical width)
  rule     max(2 dx, sigma_phys), sigma_phys = max(r_B, 0.3 lambda_dB),  r_B = G M_bh / v^2,  lambda_dB = 2 pi hbar_tilde / v,
           v = v_vir = sqrt(Phi0)  (virial-like speed of the soliton from its potential depth; no closure needed)
  rule_fp  the same with v = v_eff(sigma), the gradient closure of the code, solved as a fixed point  sigma = max(r_B, 0.3 lambda_dB)(v_eff(sigma))
           by bisection (a code could do it at run time with effective_speed() and a few trial sigmas)
Drain modes
  direct   credit to the BH (uldm_to_reservoir False, the default)
  tau0     credit to the reservoir, reservoir_tau = 0 (everything moves in the same step)
  tau1     reservoir_tau = sigma / v_eff0,  tau10 = 10 sigma / v_eff0 (v_eff0 = the closure at t = 0)
  taudef   reservoir_tau = 10 (code default, 10 Gyr >> T: nothing drains)
softening_cusp (tau modes, option --cusps): sigma (mass credited where it was removed, default here), "default" (2.5 dx) or "bh" (= softening_bh).
The cross-section scale is set per run so that dM = 3 % of the mass inside the kernel (2 pi)^1.5 sigma^3 rho_W over T (artificial
acceleration, cross_section_scale != 1, as in the pilot).
Run:  python tests/sink/tb_uldm_hui_energy.py energy --xi 1 3 --n 64 128 [--steps256 200]
      python tests/sink/tb_uldm_hui_energy.py dcount --xi 1 3 10 [--n 128]"""

from pathlib import Path
import sys
import csv
import shutil
import tempfile
import time
import argparse
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p_ in (str(PROJECT_ROOT), str(HERE)):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import cupy as cp
import numpy as np

from schronos import DressedSoliton as ds
import tb_uldm_closure_vs_resolved as pilot
import tb_uldm_hui_resolution as tb
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, effective_speed, hui_enhancement, _periodic_kernel
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT_DIR = tb.OUT_DIR
M_S = tb.M_S
KERNELS = ("2dx", "0.5rc", "rule", "rule_fp")
AUDIT_MAX_N = 128                                   # per-event audit (sim.audit_energy_events) only for N <= this (cost)


def closure(sim, sink, sigma, model="hui"):
    """(v_eff, rho_W) of the gradient closure at the sink for kernel width sigma (psi as it is now); independent copy of accrete_from_uldm's pass 1."""
    psi = cp.asarray(sim.wave_functions[0].psi)
    psik = cp.fft.fftn(psi)
    grad = [cp.fft.ifftn(1j * sim.k_space[d] * psik) for d in range(3)]
    W = _periodic_kernel(sim, cp.asnumpy(sink.positions)[0], sigma)
    return effective_speed(W, psi, grad, float(sim.h_bar_tilde), cp.asnumpy(sink.velocities)[0], float(sim.dV))


def rule_value(G, m_bh, hbar, v):
    """sigma_phys = max(r_B, 0.3 lambda_dB) for a speed v: returns (sigma_phys, r_B, 0.3 lambda_dB)."""
    r_b = G * m_bh / v ** 2
    lam = 0.3 * 2.0 * np.pi * hbar / v
    return max(r_b, lam), r_b, lam


def fixed_point_sigma(sim, sink, G, m_bh, hbar, lo, hi):
    """Bisection of f(s) = s - sigma_phys(v_eff(s)) on [lo, hi]; returns (sigma, v_eff) (hi if f < 0 everywhere, lo if f > 0)."""
    def f(s):
        v, _ = closure(sim, sink, s)
        return s - rule_value(G, m_bh, hbar, max(v, 1.0e-30))[0]
    if f(hi) < 0.0:
        return hi, closure(sim, sink, hi)[0]
    if f(lo) > 0.0:
        return lo, closure(sim, sink, lo)[0]
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < 0.0 else (lo, mid)
    s = np.sqrt(lo * hi)
    return s, closure(sim, sink, s)[0]


def build_case(st, profile, N, eps, steps, T, cusp=None):
    sol = st["profile_sol"][profile]
    half = 0.5 * st["box"]
    h = T / steps
    with tb.quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-half, half)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, m_s=M_S)
        sim.add_wave_vector(Wave_vector_class(packet_type=profile, means=[0, 0, 0], st_deviations=[0.5] * 3, simulation=sim, mass=1,
                                              omega=1, momenta=[0, 0.0, 0], spin=0, desired_soliton_mass=sol["mass"]))
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    sim.audit_energy_events = N <= AUDIT_MAX_N
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[st["m_bh"]], initial_positions=[[0.0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=eps, softening_cusp=cusp)
    sim.add_baryons(sink)
    with tb.quiet():
        sim.initialize_simulation()
    sim.wave_functions[0].psi = cp.asarray(sim.wave_functions[0].psi).astype(cp.complex128)
    return sim, sink, h


def energy_run(st, profile, N, model, sigma, mode, cusp_mode, steps, T, scale, tau, eps, baseline=False):
    """One short run; returns a dict. scale/tau are decided by the caller (from the closure at t = 0)."""
    dx = st["box"] / N
    cusp = {"sigma": sigma, "default": 2.5 * dx, "bh": eps}[cusp_mode]      # softening_cusp, always explicit: kernel width / 2.5 dx (the old default) / softening_bh
    sim, sink, h = build_case(st, profile, N, eps, steps, T, cusp)
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = model, (0.0 if baseline else scale), sigma
    sink.uldm_to_reservoir = mode != "direct"
    sink.reservoir_tau = tau
    ev = sim.evolution
    records, capturing = [], [False]
    original_compute = ev.diagnostics.compute_energy

    def recording_compute(*a, **k):
        v = original_compute(*a, **k)
        if capturing[0]:
            records.append({key: float(val) for key, val in v.items() if np.ndim(val) == 0})
        return v

    original_total = ev.compute_total_energy

    def wrapped_total(*a, **k):
        capturing[0] = True
        try:
            return original_total(*a, **k)
        finally:
            capturing[0] = False

    ev.diagnostics.compute_energy, ev.compute_total_energy = recording_compute, wrapped_total
    original = SinkNBody.accrete_from_uldm

    def spy(self, wave_functions, dt):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return original(self, wave_functions, dt)

    SinkNBody.accrete_from_uldm = spy
    t0 = time.time()
    audit = {}
    try:
        with tb.quiet():
            ev.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=max(1, steps // 8))
        if sim.audit_energy_events:
            import pandas as pd
            f = Path(ev.scribe.snapshot_directory) / "energy_events.csv"
            if f.exists():
                df = pd.read_csv(f)
                audit = dict(audit_drain=float(df.loc[df.event == "reservoir_drain", "sum"].sum()),
                             audit_between=float(df.loc[df.event == "between_events", "sum"].sum()),
                             audit_uldm_ledger=float(df.loc[df.event == "uldm_absorption", "dE_ledger"].sum()),
                             audit_uldm_sum=float(df.loc[df.event == "uldm_absorption", "sum"].sum()))
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(ev.scribe.snapshot_directory, ignore_errors=True)
    e = lambda r: r["K_total"] + r["W"] + r["U_iso"] + r["E_diss"]
    total = float(sink.mass_bh[0] + sink.mass_res[0] + sink.mass_bh_pending[0] + sink.mass_res_pending[0])
    out = dict(N=N, dx=dx, sigma=sigma, sigma_over_dx=sigma / dx, mode=mode, cusp=cusp_mode, steps=steps, h=h, scale=scale, tau=tau,
               dM=total - st["m_bh"], dM_to_bh=float(sink.mass_bh[0] + sink.mass_bh_pending[0]) - st["m_bh"],
               M_res_end=float(sink.mass_res[0] + sink.mass_res_pending[0]),
               E_diss_uldm=float(sink.E_diss_uldm_total), E_diss_kin=float(sink.E_diss_kin_total),
               dE_cons=e(records[-1]) - e(records[0]), W0=abs(records[0]["W"]), n_log=len(records), seconds=time.time() - t0, **audit)
    del sim, sink, ev
    cp.get_default_memory_pool().free_all_blocks()
    return out


def main_energy(args):
    global AUDIT_MAX_N
    AUDIT_MAX_N = args.audit_n
    G = ds.G
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_energy_"))
    rows = []
    try:
        for xi_t in args.xi:
            st = pilot.build_state(xi_t, pilot.M_SOL_UNSCALED * 1.0e3, 128)
            f = tmp / f"p_{xi_t}.dat"
            ds.write_profile(f, st["sol"])
            st["profile_sol"] = {str(f): st["sol"]}
            hbar, r_c, m_bh = st["ht"], st["r_c"], st["m_bh"]
            phi0 = hbar ** 2 * abs(st["sol"]["U"][0])
            v_vir = np.sqrt(phi0)
            s_vir, rb_vir, lam_vir = rule_value(G, m_bh, hbar, v_vir)
            dt256 = pilot.choose_dt(st, st["sol"], 256, max(st["sigma"], 2.0 * st["box"] / 256))[0]
            T = args.steps256 * dt256
            # closure-based fixed point on the N = 64 grid state (the closure at fixed sigma does not depend on N)
            eps64 = max(st["sigma"], 2.0 * st["box"] / 64)
            sim, sink, _ = build_case(st, str(f), 64, eps64, 2, 2.0 * pilot.choose_dt(st, st["sol"], 64, eps64)[0])
            s_fp, v_fp = fixed_point_sigma(sim, sink, G, m_bh, hbar, 2.0 * st["box"] / 64, 4.0 * r_c)
            del sim, sink
            cp.get_default_memory_pool().free_all_blocks()
            print(f"\n=== xi {st['xi']:.3f}: r_c {r_c:.4e}, Phi0 {phi0:.3e}, v_vir {v_vir:.3e}, r_B(v_vir) {rb_vir:.3e} ({rb_vir / r_c:.3f} r_c), "
                  f"0.3 lambda_dB(v_vir) {lam_vir:.3e} ({lam_vir / r_c:.3f} r_c) -> sigma_phys {s_vir / r_c:.3f} r_c; fixed point of the closure: "
                  f"sigma {s_fp / r_c:.3f} r_c, v_eff {v_fp:.3e}; T = {T:.3e} Gyr ({args.steps256} steps at N=256)", flush=True)
            for N in args.n:
                dx = st["box"] / N
                eps = max(st["sigma"], 2.0 * dx)
                steps = int(np.ceil(T / pilot.choose_dt(st, st["sol"], N, eps)[0]))
                base = energy_run(st, str(f), N, "hui", 2.0 * dx, "direct", "default", steps, T, 0.0, 10.0, eps, baseline=True)
                base.update(xi_target=xi_t, xi=st["xi"], model="hui", kernel="baseline", scale_rule="-")
                rows.append(base)
                print(f"  N={N} baseline: steps {steps}, dE_cons {base['dE_cons']:.3e} ({abs(base['dE_cons']) / base['W0']:.1e} |W|), {base['seconds']:.0f} s", flush=True)
                sigmas = {"2dx": 2.0 * dx, "0.5rc": 0.5 * r_c, "rule": max(2.0 * dx, s_vir), "rule_fp": max(2.0 * dx, s_fp)}
                for model in args.models:
                    for kn in args.kernels:
                        sigma = sigmas[kn]
                        bound = "FLOOR" if (kn.startswith("rule") and 2.0 * dx >= (s_vir if kn == "rule" else s_fp)) else ""
                        sim, sink, _ = build_case(st, str(f), N, eps, 2, 2.0 * pilot.choose_dt(st, st["sol"], N, eps)[0])
                        v0, rho_w = closure(sim, sink, sigma)
                        del sim, sink
                        cp.get_default_memory_pool().free_all_blocks()
                        s_fac = hui_enhancement(2.0 * np.pi * G * m_bh / (hbar * max(v0, 1.0e-30))) if model == "hui" else 1.0
                        mass_kernel = (2.0 * np.pi) ** 1.5 * sigma ** 3 * rho_w
                        # K0 from the simulation's own constants (same formula as accrete_from_uldm)
                        sim0 = tb.new_sim(16, 1.0e-6, 1)
                        k0 = 16.0 * np.pi * float(sim0.G) ** 2 * m_bh ** 2 / float(sim0.c) ** 3
                        del sim0
                        target = min(args.fraction * mass_kernel, args.max_bh_fraction * m_bh)          # dM aimed at over T
                        scale = target / (k0 * s_fac * rho_w * T)
                        taus = {"direct": 10.0, "tau0": 0.0, "tau1": sigma / v0, "tau10": 10.0 * sigma / v0, "taudef": 10.0}
                        for mode in args.modes:
                            for cusp_mode in (args.cusps if mode.startswith("tau") and mode != "taudef" else ["sigma"]):
                                r = energy_run(st, str(f), N, model, sigma, mode, cusp_mode, steps, T, scale, taus[mode], eps)
                                r.update(xi_target=xi_t, xi=st["xi"], model=model, kernel=kn, v_eff0=v0, rho_w=rho_w, s_factor=s_fac, floor=bound,
                                         sigma_over_rc=sigma / r_c, r_B_over_sigma=G * m_bh / v_vir ** 2 / sigma, phi0=phi0)
                                r["err"] = r["dE_cons"] - base["dE_cons"]
                                r["err_over_dMPhi"] = r["err"] / (r["dM"] * phi0)
                                r["err_over_W"] = r["err"] / r["W0"]
                                r["Ediss_over_dMPhi"] = r["E_diss_uldm"] / (r["dM"] * phi0)
                                r["dM_over_Mbh"] = r["dM"] / m_bh
                                r["drain_err_per_moved"] = r.get("audit_drain", float("nan")) / (r["dM_to_bh"] * phi0) if mode != "direct" and r["dM_to_bh"] > 0 else float("nan")
                                rows.append(r)
                                print(f"  N={N} {model} {kn:7s} {mode:6s}{'_cusp' + cusp_mode if mode.startswith('tau') else '':12s} sigma/rc {sigma / r_c:.3f} {bound:5s} dM/M_bh {r['dM'] / m_bh:.2e} "
                                      f"moved {r['dM_to_bh'] / r['dM']:.2f} Ediss/(dM Phi0) {r['Ediss_over_dMPhi']:+.3f} err/(dM Phi0) {r['err_over_dMPhi']:+.2e} "
                                      f"err/|W| {r['err_over_W']:+.1e} drain-audit {r.get('audit_drain', float('nan')):+.2e} ({r['seconds']:.0f} s)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write_csv(rows, OUT_DIR / f"tb_energy{args.tag}.csv")
    plot_energy(rows, OUT_DIR / f"tb_energy{args.tag}.png")


def main_dynamic(args):
    """Dynamic drain: sigma = 0.5 r_c, run length T = k sigma / v_eff0 (k = --t-over-tau), so the reservoir drains substantially
    (tau1: 1 - exp(-k), tau10: 1 - exp(-k / 10)) while the field evolves. Drift of E_cons relative to a run without absorption."""
    global AUDIT_MAX_N
    AUDIT_MAX_N = args.audit_n
    G = ds.G
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_dyn_"))
    rows = []
    sim0 = tb.new_sim(16, 1.0e-6, 1)
    k0 = 16.0 * np.pi * float(sim0.G) ** 2 / float(sim0.c) ** 3                 # times m_bh^2
    del sim0
    try:
        for xi_t in args.xi:
            st = pilot.build_state(xi_t, pilot.M_SOL_UNSCALED * 1.0e3, 128)
            f = tmp / f"p_{xi_t}.dat"
            ds.write_profile(f, st["sol"])
            st["profile_sol"] = {str(f): st["sol"]}
            hbar, r_c, m_bh = st["ht"], st["r_c"], st["m_bh"]
            phi0 = hbar ** 2 * abs(st["sol"]["U"][0])
            sigma = 0.5 * r_c
            for N in args.n:
                dx = st["box"] / N
                eps = max(st["sigma"], 2.0 * dx)
                dt_n = pilot.choose_dt(st, st["sol"], N, eps)[0]
                sim, sink, _ = build_case(st, str(f), N, eps, 2, 2.0 * dt_n)
                v0, rho_w = closure(sim, sink, sigma)
                del sim, sink
                cp.get_default_memory_pool().free_all_blocks()
                tau1 = sigma / v0
                s_fac = hui_enhancement(2.0 * np.pi * G * m_bh / (hbar * v0))
                for k in args.t_over_tau:
                    T = k * tau1
                    steps = int(np.ceil(T / dt_n))
                    target = min(args.fraction * (2.0 * np.pi) ** 1.5 * sigma ** 3 * rho_w, args.max_bh_fraction * m_bh)
                    scale = target / (k0 * m_bh ** 2 * s_fac * rho_w * T)
                    print(f"=== xi {st['xi']:.3f} N={N}: sigma = 0.5 r_c, tau1 = sigma/v_eff0 = {tau1:.3e} Gyr, T = {k:g} tau1 = {steps} steps", flush=True)
                    base = energy_run(st, str(f), N, "hui", sigma, "direct", "bh", steps, T, 0.0, 10.0, eps, baseline=True)
                    base.update(xi_target=xi_t, xi=st["xi"], kernel="baseline", T_over_tau=k)
                    rows.append(base)
                    print(f"  baseline dE_cons {base['dE_cons']:.3e} ({abs(base['dE_cons']) / base['W0']:.1e} |W|), {base['seconds']:.0f} s", flush=True)
                    for mode in args.modes:
                        taus = {"direct": 10.0, "tau0": 0.0, "tau1": tau1, "tau10": 10.0 * tau1, "taudef": 10.0}
                        for cusp_mode in (args.cusps if mode.startswith("tau") and mode != "taudef" else ["bh"]):
                            r = energy_run(st, str(f), N, "hui", sigma, mode, cusp_mode, steps, T, scale, taus[mode], eps)
                            r.update(xi_target=xi_t, xi=st["xi"], model="hui", kernel="0.5rc", T_over_tau=k, tau1=tau1, v_eff0=v0, phi0=phi0)
                            r["err"] = r["dE_cons"] - base["dE_cons"]
                            r["err_over_dMPhi"] = r["err"] / (r["dM"] * phi0)
                            r["err_over_W"] = r["err"] / r["W0"]
                            r["dM_over_Mbh"] = r["dM"] / m_bh
                            r["bh_growth"] = r["dM_to_bh"] / m_bh
                            r["moved_fraction"] = r["dM_to_bh"] / r["dM"]
                            rows.append(r)
                            print(f"  {mode:6s} cusp {cusp_mode:7s} dM/M_bh {r['dM_over_Mbh']:.3e} BH growth {r['bh_growth']:.3e} moved {r['moved_fraction']:.2f} "
                                  f"err/(dM Phi0) {r['err_over_dMPhi']:+.3e} err/|W| {r['err_over_W']:+.2e} ({r['seconds']:.0f} s)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write_csv(rows, OUT_DIR / f"tb_dynamic{args.tag}.csv")


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print("written", path)


def plot_energy(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = [r for r in rows if r["kernel"] != "baseline"]
    if not data:
        return
    xis = sorted({r["xi_target"] for r in data})
    fig, axes = plt.subplots(len(xis), 2, figsize=(11, 3.4 * len(xis)), squeeze=False)
    for i, xi in enumerate(xis):
        for j, (key, title) in enumerate((("err_over_dMPhi", "energy error / (dM Phi0)"), ("Ediss_over_dMPhi", "ULDM ledger E_diss / (dM Phi0)"))):
            ax = axes[i][j]
            for kn in sorted({r["kernel"] for r in data}):
                for mode in sorted({r["mode"] for r in data}):
                    sel = sorted([r for r in data if r["xi_target"] == xi and r["kernel"] == kn and r["mode"] == mode and r["cusp"] == "sigma"
                                  and r["model"] == "hui"], key=lambda r: r["N"])
                    if sel:
                        ax.plot([r["N"] for r in sel], [abs(r[key]) for r in sel], marker="o", label=f"{kn} {mode}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"xi={xi:g}, hui: {title}")
            ax.set_xlabel("N")
            if i == 0 and j == 0:
                ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("written", path)


def main_dcount(args):
    G = ds.G
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_dcount_"))
    rows = []
    try:
        for xi_t in args.xi:
            try:
                st = pilot.build_state(xi_t, pilot.M_SOL_UNSCALED * 1.0e3, 128)
            except Exception as e:
                print(f"xi {xi_t}: state failed {e!r}")
                continue
            f = tmp / f"p_{xi_t}.dat"
            ds.write_profile(f, st["sol"])
            st["profile_sol"] = {str(f): st["sol"]}
            hbar, r_c, m_bh = st["ht"], st["r_c"], st["m_bh"]
            v_vir = np.sqrt(hbar ** 2 * abs(st["sol"]["U"][0]))
            print(f"\n=== xi {st['xi']:.3f}: r_B(v_vir)/r_c {G * m_bh / v_vir ** 2 / r_c:.3f}, a_B/r_c {st['a_b'] / r_c:.3f}, sigma_ref/r_c {st['sigma'] / r_c:.3f}", flush=True)
            for N in args.n:
                dx = st["box"] / N
                eps = max(st["sigma"], 2.0 * dx)
                for frac in args.sigma_frac:
                    sigma = frac * r_c
                    if sigma < 1.5 * dx:
                        continue
                    sim, sink, _ = build_case(st, str(f), N, eps, 2, 2.0 * pilot.choose_dt(st, st["sol"], N, eps)[0])
                    v0, rho_w = closure(sim, sink, sigma)
                    del sim, sink
                    cp.get_default_memory_pool().free_all_blocks()
                    for model in ("area", "hui"):
                        r = tb.soliton_case(pilot, st, str(f), N, model, eps, sigma, 10)
                        r.update(xi_target=xi_t, xi=st["xi"], sigma_over_rc=frac, r_B_over_sigma=G * m_bh / v_vir ** 2 / sigma, v_eff0=v0, rho_w=rho_w,
                                 xi_eff=2.0 * np.pi * G * m_bh / (hbar * max(v0, 1e-30)), r_B_eff_over_sigma=G * m_bh / max(v0, 1e-30) ** 2 / sigma)
                        rows.append(r)
                        print(f"  N={N} {model:4s} sigma/rc {frac:5.2f} r_B/sigma {r['r_B_over_sigma']:.2f} rate {r['rate']:.4e} xi_eff {r['xi_eff']:.2f}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for r in rows:     # hui(sigma) / area at the smallest sigma of the same (xi, N): the "resolved density" rate
        ref = [q for q in rows if q["xi_target"] == r["xi_target"] and q["N"] == r["N"] and q["model"] == "area"]
        r["over_area_smallest_sigma"] = r["rate"] / min(ref, key=lambda q: q["sigma_over_rc"])["rate"]
    write_csv(rows, OUT_DIR / f"tb_dcount{args.tag}.csv")
    plot_dcount(rows, OUT_DIR / f"tb_dcount{args.tag}.png")


def plot_dcount(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for xi in sorted({r["xi_target"] for r in rows}):
        for model, ls in (("area", "--"), ("hui", "-")):
            sel = sorted([r for r in rows if r["xi_target"] == xi and r["model"] == model], key=lambda r: r["sigma_over_rc"])
            ax.plot([r["sigma_over_rc"] for r in sel], [r["over_area_smallest_sigma"] for r in sel], ls, marker="o", label=f"xi={xi:g} {model}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sigma / r_c")
    ax.set_ylabel("rate / area rate at the smallest sigma")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("written", path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("energy")
    e.add_argument("--xi", type=float, nargs="+", default=[1.0, 3.0])
    e.add_argument("--n", type=int, nargs="+", default=[64, 128, 256])
    e.add_argument("--steps256", type=int, default=200)
    e.add_argument("--fraction", type=float, default=0.03, help="dM / mass inside the kernel over T")
    e.add_argument("--max-bh-fraction", type=float, default=0.05, help="cap on dM / M_bh over T (keeps the response linear)")
    e.add_argument("--models", nargs="+", default=["hui"])
    e.add_argument("--kernels", nargs="+", default=list(KERNELS), choices=list(KERNELS))
    e.add_argument("--modes", nargs="+", default=["direct", "tau0", "tau1", "tau10", "taudef"])
    e.add_argument("--cusps", nargs="+", default=["sigma"], choices=["sigma", "default", "bh"], help="softening_cusp of the tau modes")
    e.add_argument("--audit-n", type=int, default=128, help="per-event audit for N <= this")
    e.add_argument("--tag", default="")
    y = sub.add_parser("dynamic")
    y.add_argument("--xi", type=float, nargs="+", default=[1.0])
    y.add_argument("--n", type=int, nargs="+", default=[64])
    y.add_argument("--t-over-tau", type=float, nargs="+", default=[2.0], help="T = this * sigma / v_eff0 (sigma = 0.5 r_c)")
    y.add_argument("--modes", nargs="+", default=["direct", "tau0", "tau1", "tau10"])
    y.add_argument("--cusps", nargs="+", default=["bh", "default"], choices=["sigma", "default", "bh"])
    y.add_argument("--fraction", type=float, default=0.03)
    y.add_argument("--max-bh-fraction", type=float, default=0.05)
    y.add_argument("--audit-n", type=int, default=0)
    y.add_argument("--tag", default="")
    d = sub.add_parser("dcount")
    d.add_argument("--xi", type=float, nargs="+", default=[1.0, 3.0, 10.0])
    d.add_argument("--n", type=int, nargs="+", default=[128])
    d.add_argument("--sigma-frac", type=float, nargs="+", default=[0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5])
    d.add_argument("--tag", default="")
    args = p.parse_args()
    {"energy": main_energy, "dcount": main_dcount, "dynamic": main_dynamic}[args.mode](args)


if __name__ == "__main__":
    main()

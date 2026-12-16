"""Test: SinkNBody.accrete_from_uldm, uldm_model="hui", physical scale 1.0, against the analytic rate of Hui, Ostriker,
Tremaine & Witten (arXiv:1610.08297, Eqs. 55-56):
    dM/dt = 32 pi^2 (G M)^3 m rho / (hbar c^3 v [1 - exp(-alpha)]),   alpha = 2 pi G M m / (hbar v),
which is K0 S(alpha) rho with K0 = 16 pi (G M)^2 / c^3 (alpha << 1: the geometric rate, alpha >> 1: 32 pi^2 (GM)^3 m rho/(hbar c^3 v)).
The analytic side is evaluated here in SI with astropy constants, independently of sim.G, sim.c, sim.h_bar_tilde and of the code's K0,
so a unit error in the code would show up as a ratio far from 1.
Setup: uniform plane wave psi = sqrt(rho0) exp(i k x) (rho0 stays uniform, W is normalised, so rho_W = rho0 and v_eff = |hbar_tilde k - V|),
real Simulation_Class.evolve loop with sink_accretion and sink_accretion_uldm, use_gravity=False (no focusing, so rho_W stays rho0),
uldm_kernel_sigma fixed in physical units. Expected gain = analytic rate x sum of the dt of the actual accrete_from_uldm calls."""

from pathlib import Path
import sys
import io
import contextlib
import shutil
import time
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np
from astropy import constants, units

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function

BOX, RHO0, SIGMA, NSTEPS = 8.0, 1.0e4, 2.0, 10        # half box [kpc], rho0 [Msun/kpc^3], kernel sigma [kpc], steps of the run
L = 2.0 * BOX
TOL = 1.0e-2           # code/analytic: the rate itself is exact to ~1e-6 for a plane wave; 1e-2 covers the rounding of psi
                       # (a removed fraction of 1e-13 per cell is quantised at ~1e-3 of itself in float64)
TOL_N = 3.0e-3         # spread between resolutions


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def hui_rate_si(M_msun, rho_msun_kpc3, v_kpc_gyr, m_ev):
    """Eq. 55 in SI (independent of the code), returned in Msun/Gyr; also returns alpha."""
    G, c, hbar = constants.G.si.value, constants.c.si.value, constants.hbar.si.value
    M = (M_msun * units.Msun).si.value
    rho = (rho_msun_kpc3 * units.Msun / units.kpc ** 3).si.value
    v = (v_kpc_gyr * units.kpc / units.Gyr).si.value
    m = (m_ev * units.eV / constants.c ** 2).si.value
    alpha = 2.0 * np.pi * G * M * m / (hbar * v)
    rate = 32.0 * np.pi ** 2 * (G * M) ** 3 * m * rho / (hbar * c ** 3 * v * (-np.expm1(-alpha)))
    return (rate * units.kg / units.s).to(units.Msun / units.Gyr).value, alpha


def run_case(N, M, m_s, h, V=0.0):
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=NSTEPS * h, h=h, order_of_evolution=2, m_s=m_s,
                               use_gravity=False, use_units=True, use_sponge=False, self_int=False)
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    with quiet():
        wf = Wave_function(sim, packet_type="blank", means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    k = 2.0 * np.pi / L
    wf.psi = (np.sqrt(RHO0) * cp.exp(1j * k * cp.asarray(sim.grids[0]))).astype(cp.complex128)
    sim.wave_functions.append(wf)
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M], initial_positions=[[0.3, -0.2, 0.1]],
                     initial_velocities=[[V, 0.0, 0.0]])
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = "hui", 1.0, SIGMA
    sim.add_baryons(sink)
    with quiet():
        sim.initialize_simulation()
    calls = []
    original = SinkNBody.accrete_from_uldm

    def spy(self, wave_functions, dt):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # unresolved tails are checked through the report below
            out = original(self, wave_functions, dt)
        calls.append((dt, self.uldm_last_report["dM"], self.uldm_last_report["dM_field"], self.uldm_last_report["unresolved_mass_fraction"]))
        return out

    psi0 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    SinkNBody.accrete_from_uldm = spy
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    gain = (float(sink.mass_bh[0]) - M) + float(sink.mass_bh_pending[0])      # compensated: mass_bh alone is quantised at ulp(M)
    psi1 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    dt_sum = sum(c[0] for c in calls)
    v_eff = abs(sim.h_bar_tilde * k - V)
    rate, alpha = hui_rate_si(M, RHO0, v_eff, m_s)
    return dict(calls=calls, gain=gain, psi_loss=psi0 - psi1, dt_sum=dt_sum, expected=rate * dt_sum, alpha=alpha,
                v_eff=v_eff, report_dM=sum(c[1] for c in calls), report_field=sum(c[2] for c in calls), unresolved=max(c[3] for c in calls), psi0=psi0)


def check_units():
    """The code's constants and K0 against the SI values (guards a unit conversion error independently of the rate test)."""
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=16, total_time=1e-3, h=1e-3, use_gravity=False)
    M = 1.0e9
    k0_code = 16.0 * np.pi * sim.G ** 2 * M ** 2 / sim.c ** 3                                    # kpc^3/Gyr
    k0_si = 16.0 * np.pi * (constants.G.si.value * (M * units.Msun).si.value) ** 2 / constants.c.si.value ** 3
    k0_si = (k0_si * units.m ** 3 / units.s).to(units.kpc ** 3 / units.Gyr).value
    hbar_tilde_si = constants.hbar.si.value / (2.5e-22 * units.eV / constants.c ** 2).si.value
    hbar_tilde_si = (hbar_tilde_si * units.m ** 2 / units.s).to(units.kpc ** 2 / units.Gyr).value
    print(f"units: K0(M=1e9) code {k0_code:.6e}, SI {k0_si:.6e} kpc^3/Gyr; hbar_tilde code {sim.h_bar_tilde:.6e}, SI {hbar_tilde_si:.6e} kpc^2/Gyr")
    assert abs(k0_code / k0_si - 1.0) < 1.0e-4 and abs(sim.h_bar_tilde / hbar_tilde_si - 1.0) < 1.0e-4
    print("PASS: K0 and hbar_tilde agree with the SI values")


def report_case(name, r):
    ratio = r["gain"] / r["expected"]
    print(f"  {name}: alpha {r['alpha']:.3e}, v_eff {r['v_eff']:.4g} kpc/Gyr, steps {len(r['calls'])}, sum dt {r['dt_sum']:.3e} Gyr, "
          f"gain {r['gain']:.6e}, analytic {r['expected']:.6e} Msun, ratio {ratio:.6f}, psi loss {r['psi_loss']:.3e}, "
          f"gain/psi0 {r['gain'] / r['psi0']:.2e}")
    return ratio


def check_regimes():
    # alpha << 1: light boson (m = 2.5e-26 eV), v = hbar_tilde k ~ 3e4 kpc/Gyr (0.1 c), M = 1e11 Msun; h follows the Schroedinger step limit
    # alpha >> 1: default m = 2.5e-22 eV, M = 1e9 Msun, sink moving with V = 1 kpc/Gyr (v_eff = hbar_tilde k - V)
    cases = {"alpha<<1": dict(M=1.0e11, m_s=2.5e-26, h=5.0e-7, V=0.0),
             "alpha~1": dict(M=1.0e11, m_s=7.0e-25, h=1.0e-5, V=0.0),
             "alpha>>1": dict(M=1.0e9, m_s=2.5e-22, h=1.0e-3, V=1.0)}
    for name, kw in cases.items():
        ratios = {}
        for N in (16, 32):
            t0 = time.time()
            r = run_case(N, **kw)
            ratios[N] = report_case(f"{name} N={N} ({time.time() - t0:.0f} s)", r)
            assert abs(ratios[N] - 1.0) < TOL, f"{name} N={N}: code/analytic = {ratios[N]:.6f}"
            # the sink gains what the field loses: per call (cellwise sums) and, within the rounding of the total, in the grid sum
            print(f"    unresolved mass fraction (max per call) {r['unresolved']:.2e}")
            assert r["unresolved"] < 1.0e-3, "a visible part of the absorption is below the float resolution of psi"
            assert abs(r["report_dM"] - r["report_field"]) <= 1.0e-9 * r["report_field"]
            assert abs(r["gain"] - r["report_dM"]) <= 1.0e-9 * r["report_dM"]
            assert abs(r["psi_loss"] - r["gain"]) <= 1.0e-3 * r["gain"] + 1.0e-14 * r["psi0"], "psi mass loss != sink gain"
        assert abs(ratios[16] - ratios[32]) < TOL_N, f"{name}: rate depends on N: {ratios}"
    print("PASS: hui model reproduces Hui et al. Eq. 55 in both regimes, independent of N")


def main():
    check_units()
    check_regimes()
    print("PASS")
    return True


if __name__ == "__main__":
    main()

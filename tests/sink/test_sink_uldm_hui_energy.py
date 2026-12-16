"""Test: energy bookkeeping of the ULDM absorption with the reservoir drain, soliton + central BH (gravity ON), "hui" model.

Measured by tb_uldm_hui_energy.py (tests/sink/results/tb/), reproduced here at N = 64, xi = 1, kernel sigma = 0.5 r_c, a short run
(200 steps of the N = 256 time step), absorption accelerated by cross_section_scale to dM ~ 5 % of M_bh:
 a) softening_cusp == softening_bh: the drain moves mass between identical Gaussians and books NOTHING (E_diss_kin_total == 0), for the
    instant (tau = 0) and the gradual (tau = sigma / v_eff) drain, and the drift of E_cons = K + W + U_iso + E_diss relative to a run
    without absorption is < 1.2e-8 |W| and < 1.2e-6 dM Phi0 (measured 5.6e-9 |W|, 5.5e-7 dM Phi0; Phi0 = hbar^2 |U_sol(0)|);
 b) softening_cusp = the old default (2.5 dx) != softening_bh: the unbooked grid-sink cross energy of the moved mass makes the drift
    -0.035 dM Phi0 (measured, tau = 0): the test only requires it to be below -0.017 dM Phi0, i.e. the effect is real and the test of
    (a) can fail.
NOT claimed: anything about other N, xi, kernels or a drain that is long compared with the soliton crossing time (see the study)."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for p in (str(PROJECT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import cupy as cp
import tempfile
import shutil

from schronos import DressedSoliton as ds
import tb_uldm_closure_vs_resolved as pilot
import tb_uldm_hui_resolution as tb
import tb_uldm_hui_energy as te
from schronos.Classes.Nbody_classes.Sink_N_Body import hui_enhancement

N, XI, STEPS256 = 64, 1.0, 200
TOL_W, TOL_DMPHI, DEFAULT_CUSP_MIN = 1.2e-8, 1.2e-6, 0.017


def main():
    G = ds.G
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_energy_test_"))
    try:
        st = pilot.build_state(XI, pilot.M_SOL_UNSCALED * 1.0e3, 128)
        f = tmp / "p.dat"
        ds.write_profile(f, st["sol"])
        st["profile_sol"] = {str(f): st["sol"]}
        hbar, r_c, m_bh = st["ht"], st["r_c"], st["m_bh"]
        phi0 = hbar ** 2 * abs(st["sol"]["U"][0])
        dt256 = pilot.choose_dt(st, st["sol"], 256, max(st["sigma"], 2.0 * st["box"] / 256))[0]
        T = STEPS256 * dt256
        dx = st["box"] / N
        eps = max(st["sigma"], 2.0 * dx)
        steps = int(np.ceil(T / pilot.choose_dt(st, st["sol"], N, eps)[0]))
        sigma = 0.5 * r_c
        sim, sink, _ = te.build_case(st, str(f), N, eps, 2, 2.0 * pilot.choose_dt(st, st["sol"], N, eps)[0])
        v0, rho_w = te.closure(sim, sink, sigma)
        sim0 = tb.new_sim(16, 1.0e-6, 1)
        k0 = 16.0 * np.pi * float(sim0.G) ** 2 * m_bh ** 2 / float(sim0.c) ** 3
        del sim, sink, sim0
        cp.get_default_memory_pool().free_all_blocks()
        s_fac = hui_enhancement(2.0 * np.pi * G * m_bh / (hbar * v0))
        target = min(0.03 * (2.0 * np.pi) ** 1.5 * sigma ** 3 * rho_w, 0.05 * m_bh)
        scale = target / (k0 * s_fac * rho_w * T)
        te.AUDIT_MAX_N = 0
        base = te.energy_run(st, str(f), N, "hui", sigma, "direct", "bh", steps, T, 0.0, 10.0, eps, baseline=True)
        for mode, tau, cusp in (("tau0", 0.0, "bh"), ("tau1", sigma / v0, "bh"), ("tau0", 0.0, "default")):
            r = te.energy_run(st, str(f), N, "hui", sigma, mode, cusp, steps, T, scale, tau, eps)
            err = r["dE_cons"] - base["dE_cons"]
            e_w, e_m = abs(err) / r["W0"], err / (r["dM"] * phi0)
            print(f"  {mode} cusp={cusp}: dM/M_bh {r['dM'] / m_bh:.3f}, moved {r['dM_to_bh'] / r['dM']:.3f}, E_diss_kin {r['E_diss_kin']:.3e}, "
                  f"err/|W| {e_w:.2e}, err/(dM Phi0) {e_m:+.2e}")
            assert r["dM"] > 0.02 * m_bh and r["dM_to_bh"] > 0.0, "nothing was absorbed / drained"
            if cusp == "bh":
                assert r["E_diss_kin"] == 0.0, "the drain between equal widths must book no energy"
                assert e_w < TOL_W and abs(e_m) < TOL_DMPHI, f"energy drift {e_w:.2e} |W|, {e_m:.2e} dM Phi0"
            else:
                assert e_m < -DEFAULT_CUSP_MIN, f"the unbooked drain energy of the old default cusp is not visible: {e_m:.3e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: softening_cusp == softening_bh: drain books no energy, drift < 1.2e-8 |W|; cusp 2.5 dx: unbooked drain energy < -0.017 dM Phi0")


if __name__ == "__main__":
    main()

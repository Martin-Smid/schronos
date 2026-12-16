"""Test: resolution independence of the ULDM absorption closures ("area", "hui") when the kernel width is FIXED in physical units
(measured by tb_uldm_hui_resolution.py, results in tests/sink/results/tb/):
 1. Standing wave (density structure on the de Broglie scale), kernel sigma = 2 / k (k = wave number), sink at several positions:
    the rate equals the closed-form point-absorber rate K0 S(xi) rho0 (Hui et al. 2016, Eq. 55; S = 1 for "area") within 3e-3 at
    every position and at N = 32 and 64 (measured: 1e-3).
 2. Dressed soliton + central BH (xi = 1, gravity ON, the pilot setup), fixed sigma = 0.5 r_c: rate(N = 32) / rate(N = 64) = 1
    within 5e-3 (measured 1.4e-3 for both models).
NOT asserted (measured, see the study): the default hui kernel (2 grid spacings) is NOT resolution independent, and a kernel narrower
than the de Broglie wavelength makes the rate depend on the sink position."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for p in (str(PROJECT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import tb_uldm_hui_resolution as tb

TOL_WAVE, TOL_SOLITON = 3.0e-3, 5.0e-3


def check_standing_wave():
    G, c, hbar = tb.constants()
    L = 2.0 * tb.HALF_BOX
    k = 2.0 * np.pi * tb.MODE_K / L
    dt = 0.9 * 2.0 / (3.0 * np.pi) * (L / 64) ** 2 / hbar
    lam = 2.0 * np.pi / k
    for model in ("area", "hui"):
        for N in (32, 64):
            for f in (0.0, 0.5, 1.0):                         # antinode, in between, node
                ratio, err = tb.run_wave(N, model, "standing", 1.0, 2.0 / k, f * lam / 4.0, dt, G, c, hbar)
                assert not err, f"{model} N={N}: {err}"
                print(f"  standing {model} N={N} x0={f} lambda/4: rate / closed form = {ratio:.5f}")
                assert abs(ratio - 1.0) < TOL_WAVE, f"{model} N={N} f={f}: {ratio}"
    print("PASS: standing wave, sigma k = 2: closed-form rate for both models, any position, N = 32 and 64")


def check_soliton():
    import tempfile
    import shutil
    from schronos import DressedSoliton as ds
    import tb_uldm_closure_vs_resolved as pilot
    m_sol = pilot.M_SOL_UNSCALED * 1.0e3
    st = pilot.build_state(1.0, m_sol, 128)
    tmp = Path(tempfile.mkdtemp(prefix="tb_hui_res_test_"))
    try:
        f = tmp / "p.dat"
        ds.write_profile(f, st["sol"])
        st["profile_sol"] = {str(f): st["sol"]}
        sigma = 0.5 * st["r_c"]
        for model in ("area", "hui"):
            rates = {}
            for N in (32, 64):
                eps = max(st["sigma"], 2.0 * st["box"] / N)
                rates[N] = tb.soliton_case(pilot, st, str(f), N, model, eps, sigma, 10)["rate"]
            ratio = rates[32] / rates[64]
            print(f"  soliton xi=1 {model}: rate(32)/rate(64) = {ratio:.5f}")
            assert abs(ratio - 1.0) < TOL_SOLITON, f"{model}: {ratio}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: soliton + BH, fixed sigma = 0.5 r_c: rate independent of N (32 vs 64)")


if __name__ == "__main__":
    check_standing_wave()
    check_soliton()
    print("PASS")

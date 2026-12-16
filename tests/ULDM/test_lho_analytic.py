"""Test: the Schroedinger solver alone (use_units=False: hbar = m = 1, use_gravity=False) against the exact linear harmonic oscillator
in 1D, 2D and 3D, plus the analytic helpers of schronos/Functions/Schrodinger_eq_functions.py against the textbook formulas.
Complements tests/other/test_lho_analytic.py (1D ground / coherent / squeezed states). The exact solutions and the run / comparison
code are in tests/ULDM/lho_analytic/lho_common.py (written independently of the helpers).

  (a) helpers: coefficient_nd, energy_nd (hbar), lin_harmonic_oscillator (default ground state, quantum_numbers argument);
  (b) excited eigenstate n = (2, 1, 1)[:d], omega = (1, 1.3, 0.8)[:d], d = 1, 2, 3: L2 error of psi (with the phase exp(-iEt)), order 2
      falls by 4 when h is halved, energy and mass conserved;
  (c) displaced Gaussian (coherent state, 3D): L2 error of psi, centre and width, order 2 falls by 4;
  (d) order 4 (eigenstate and coherent state, 3D): errors far below order 2.
N = 32, box 16, one period 2 pi, snapshots at t = 0, T/2, T. Interior snapshots of order 2 are synchronised (pending half kick), see lho_common.analyse.
Measured; limits are ~3x the measured values."""
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / "lho_analytic"))

import cupy as cp
import lho_common as lc
from schronos.Functions import Schrodinger_eq_functions as sef

N, L = 32, 16.0
TP = 2 * np.pi
OMEGA = (1.0, 1.3, 0.8)


def check_helpers():
    from math import factorial
    for n, om, hb in (([0], 1.0, 1.0), ([1, 2, 0], 1.3, 1.0), ([0, 0, 0], 2.0, 3.0)):
        book = (om / hb / np.pi) ** (len(n) / 4) / np.sqrt(np.prod([2.0 ** k * factorial(k) for k in n]))
        assert abs(sef.coefficient_nd(n, om, hb) / book - 1) < 1e-12, f"coefficient_nd {n}"
    for n, om, hb in (([1, 0], 2.0, 3.0), ([2, 1, 1], 1.3, 1.0)):
        assert abs(sef.energy_nd(n, omega=om, hbar=hb) - hb * om * (sum(n) + len(n) / 2)) < 1e-12, f"energy_nd {n}"
    for d in (1, 2, 3):
        ax = np.linspace(-8, 8, 32, endpoint=False)
        grids = np.meshgrid(*[ax] * d, indexing="ij")
        sim = SimpleNamespace(grids=[cp.asarray(g) for g in grids], dim=d, means=[0.0] * d, dx=[ax[1] - ax[0]] * d, omega=1.0,
                              h_bar_tilde=1, st_deviations=[1 / np.sqrt(w) for w in OMEGA[:d]])
        for n in (None, [2, 1, 1][:d]):
            psi = cp.asnumpy(sef.lin_harmonic_oscillator(sim, n))
            case = lc.Case("h", d, "eigen", OMEGA, n=n or (0, 0, 0))
            exact = cp.asnumpy(lc.outer([cp.asarray(f[0]) for f in case.factors([ax] * d, [0.0])])).real
            exact = exact / np.sqrt(np.sum(exact ** 2) * sim.dx[0] ** d)
            assert np.abs(psi - exact).max() < 1e-12 * max(1.0, np.abs(exact).max()), f"lin_harmonic_oscillator d={d} n={n}"


def run(case, order, m):
    r = lc.run_case(case, N, L, order, TP / m, TP, 2)
    return lc.summarise(r, case)


def main():
    t0 = time.time()
    lc.selftest()
    check_helpers()
    out = {}
    for d in (1, 2, 3):
        c = lc.Case("eigen", d, "eigen", OMEGA, n=(2, 1, 1))
        b = run(c, 2, 200)
        out[f"eigen d={d}"] = (b["err_max"], b["E_drift"] / c.energy)
        assert b["err_max"] < 5e-3, f"d={d} eigenstate error {b['err_max']:.2e}"
        if d == 3:
            a = run(c, 2, 100)
            assert 3.5 < a["err_max"] / b["err_max"] < 4.5, f"order 2 must fall by 4, got {a['err_max'] / b['err_max']:.2f}"
        assert b["E_drift"] < 1e-5 * c.energy and b["mass_dev"] < 1e-11 and b["width_err"] < 1e-3, f"d={d} {b}"
    c = lc.Case("coherent", 3, "gauss", (1.0, 1.0, 1.0), x0=(2.0, 1.5, 1.0))
    a, b = run(c, 2, 100), run(c, 2, 200)
    out["coherent d=3"] = (a["err_max"], b["err_max"], b["centre_err"])
    assert b["err_max"] < 5e-3 and b["centre_err"] < 2e-3 and b["width_err"] < 5e-4, f"coherent {b}"
    assert 3.5 < a["err_max"] / b["err_max"] < 4.5, "coherent: order 2 must fall by 4"
    for case in (lc.Case("eigen", 3, "eigen", OMEGA, n=(2, 1, 1)), c):
        s = run(case, 4, 50)
        out[f"order 4 {case.kind}"] = (s["err_max"],)
        assert s["err_max"] < 1e-4 and s["centre_err"] < 5e-6 and s["width_err"] < 1e-5 and s["mass_dev"] < 1e-11, f"order 4 {case.kind} {s}"
    for k, v in out.items():
        print(f"{k}: " + ", ".join(f"{x:.2e}" for x in v))
    print(f"PASS: LHO helpers and solver against the exact oscillator in 1D, 2D, 3D ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()

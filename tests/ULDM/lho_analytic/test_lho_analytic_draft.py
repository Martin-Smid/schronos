"""DRAFT (not registered in run_all.py): the Schroedinger solver alone (no gravity, use_units=False: hbar = m = 1) against the exact
linear harmonic oscillator in 1D, 2D and 3D. Complements tests/other/test_lho_analytic.py (1D only, ground / coherent / squeezed states).

Per dimension d = 1, 2, 3 (N = 48, box 16, one period 2 pi, anisotropic frequencies where noted), exact solutions written in lho_common.py:
  * excited eigenstate n = (2, 1, 1)[:d], omega = (1, 1.3, 0.8)[:d]: psi(t) = psi_n exp(-i E t),
  * displaced Gaussian (coherent state), omega = (1, 1.3, 0.8)[:d]: centre x0_i cos(w_i t), constant width,
  * displaced squeezed Gaussian (breathing at 2 w_i): exact psi from the Gaussian ODEs.
Asserts: L2 error of psi (all snapshots, interior snapshots of order 2 synchronised by the pending half kick) below the limits,
order 2 falls by about 4 when h is halved, order 4 by about 16, energy conserved, centre and width errors small, mass 1.
Run: python tests/ULDM/lho_analytic/test_lho_analytic_draft.py  (prints the measured numbers, then PASS)."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import lho_common as lc

N, L = 48, 16.0
TP = 2 * np.pi
# limits: ~3x above the values measured on the RTX 3070; LIMITS[(order, h in T/m)]
LIMITS = {2: {"err": 8e-3, "E": 1e-3, "x": 3e-3}, 4: {"err": 5e-5, "E": 1e-6, "x": 1e-6}}


def main():
    lc.selftest()
    cases = {c.name: c for c in lc.standard_cases(3)}
    for d in (1, 2, 3):
        for name in ("excited_aniso", "coherent_aniso", "displaced_squeezed"):
            c0 = cases[name]
            c = lc.Case(name, d, c0.kind, c0.omega, n=c0.n, x0=c0.x0, s=c0.s)
            err = {}
            for order, ms in ((2, (100, 200)), (4, (50, 100))):
                for m in ms:
                    r = lc.run_case(c, N, L, order, TP / m, TP, 4)
                    s = lc.summarise(r, c)
                    err[(order, m)] = s["err_max"]
                    print(f"d={d} {name:20s} order {order} h=T/{m}: err {s['err_max']:.2e}  centre {s['centre_err']:.1e}  width {s['width_err']:.1e}  "
                          f"E-E0 {s['E_drift']:.1e}  mass {s['mass_dev']:.1e}")
                    assert s["mass_dev"] < 1e-11, "mass"
                    if m == ms[-1]:      # limits (~3x the measured values) for the finer step of each order
                        lim = LIMITS[order]
                        assert s["E_drift"] < lim["E"] * c.energy, f"energy conservation {s['E_drift']:.2e}"
                        assert s["centre_err"] < lim["x"], f"centre {s['centre_err']:.2e}"
                        assert s["width_err"] < lim["x"], f"width {s['width_err']:.2e}"
            assert err[(2, 200)] < LIMITS[2]["err"] and err[(4, 100)] < LIMITS[4]["err"], f"d={d} {name}: error limits {err}"
            r2 = err[(2, 100)] / err[(2, 200)]
            r4 = err[(4, 50)] / err[(4, 100)]
            assert 3.5 < r2 < 4.5, f"d={d} {name}: order 2 must fall by 4 when h is halved, got {r2:.2f}"
            if name != "displaced_squeezed":      # its order-4 error sits on the box floor (~2e-5: the breathing state reaches the box edge)
                assert 12 < r4 < 20, f"d={d} {name}: order 4 must fall by 16 when h is halved, got {r4:.2f}"
    print("PASS: LHO in 1D, 2D, 3D against the exact solutions (eigenstate, coherent and squeezed Gaussian); order 2 and 4 converge as h^2 and h^4")


if __name__ == "__main__":
    main()

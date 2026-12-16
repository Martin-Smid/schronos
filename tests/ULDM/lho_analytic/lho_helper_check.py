"""Check of the analytic helpers in schronos/Functions/Schrodinger_eq_functions.py against the textbook formulas
(lho_common.py). Run from the repository root:  python tests/ULDM/lho_analytic/lho_helper_check.py
Prints a line per check; nothing is written. Needs a GPU only for the grid arrays (no time evolution)."""
import io
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from math import factorial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

import cupy as cp
import lho_common as lc
from schronos.Functions import Schrodinger_eq_functions as sef


def main():
    # 1) coefficient_nd: textbook (beta^2/pi)^(d/4) / sqrt(prod 2^n n!) with beta^2 = omega / hbar
    for n, om, hb in (([0], 1.0, 1.0), ([0, 0], 1.0, 1.0), ([1, 2, 0], 1.3, 1.0), ([0, 0, 0], 2.0, 3.0)):
        d = len(n)
        book = (om / hb / np.pi) ** (d / 4) / np.sqrt(np.prod([2.0 ** k * factorial(k) for k in n]))
        got = sef.coefficient_nd(n, om, hb)
        print(f"coefficient_nd n={n} omega={om} hbar={hb}: helper {got:.6g}  textbook {book:.6g}  ratio {got / book:.6g}"
              f"  (helper exponent d/2 instead of d/4: ratio = (beta^2/pi)^(d/4))")

    # 2) energy_nd: textbook E = hbar omega (sum n + d/2)
    for n, om, hb in (([0], 1.0, 1.0), ([1, 0, 0], 1.0, 1.0), ([2, 1, 1], 1.3, 1.0), ([1, 0], 2.0, 3.0)):
        book = hb * om * (sum(n) + 0.5 * len(n))
        with redirect_stdout(io.StringIO()) as buf:       # the helper prints hbar
            got = sef.energy_nd(n, omega=om, hbar=hb)
        print(f"energy_nd n={n} omega={om} hbar={hb}: helper {got:.6g}  textbook {book:.6g}  stray print: {buf.getvalue().strip()!r}")
    # isotropic only: energy_nd takes one omega for all dimensions
    print("energy_nd takes one omega (no per-axis frequencies); lin_harmonic_oscillator takes only quantum numbers [0] * dim")

    # 3) lin_harmonic_oscillator (via the 'LHO' packet) against the textbook ground state, mean shift and omega fallback
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_function_class import Wave_function

    for d in (1, 2, 3):
        for label, omega, sd, means in (("sigma = 1/sqrt(omega_i)", (1.0, 1.3, 0.8), None, (0.0,) * 3),
                                        ("sigma = 0 -> omega fallback (isotropic, omega = 1.7)", (1.7, 1.7, 1.7), (0.0,) * 3, (0.0,) * 3),
                                        ("shifted by means", (1.0, 1.3, 0.8), None, (1.0, -0.5, 0.7))):
            om = omega[:d]
            sigmas = [1 / np.sqrt(w) for w in om] if sd is None else list(sd[:d])
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                sim = Simulation_Class(dim=d, boundaries=[(-8.0, 8.0)] * d, N=32, total_time=1.0, h=0.01, use_gravity=False, use_units=False)
                wf = Wave_function(sim, packet_type="LHO", means=list(means[:d]), st_deviations=sigmas, momenta=[0] * d, omega=omega[0])
            axes = lc.axes_of(sim)
            dV = float(np.prod(sim.dx))
            case = lc.Case("g", d, "gauss", om, x0=means, s=[1 / np.sqrt(w) for w in om])
            exact = cp.asnumpy(lc.outer([cp.asarray(f[0]) for f in case.factors(axes, [0.0])]))
            exact = exact / np.sqrt(np.sum(np.abs(exact) ** 2) * dV)
            diff = np.abs(np.asarray(wf.psi) - exact).max() / np.abs(exact).max()
            print(f"lin_harmonic_oscillator d={d} {label}: max|helper - textbook| / max = {diff:.2e}")
    print("quantum numbers: lin_harmonic_oscillator has quantum_numbers = [0] * dim hard-wired, so no excited state is available through it")


if __name__ == "__main__":
    main()

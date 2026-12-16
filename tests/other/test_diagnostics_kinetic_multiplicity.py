"""Regression check: the kinetic energy of a wave function with multiplicity n carries n^2 (density = n^2 |psi|^2).

Diagnostics._compute_kinetic_energy must give K_flow, U_quantum and K_total = K_flow + U_quantum that all scale as n^2:
    1) plane wave A exp(i k x): K_total = 0.5 hbar^2 k^2 A^2 n^2 V, U_quantum = 0,
    2) psi = a(x) exp(i k0 x) with a = 1 + b cos(k1 x) (positive): U_quantum = 0.5 hbar^2 n^2 int |a'|^2,
       K_flow = 0.5 hbar^2 n^2 k0^2 int a^2, n = 2 over n = 1 is exactly 4 for every term."""

from pathlib import Path
from contextlib import redirect_stdout
import io
import sys

import cupy as cp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Diagnostics_Class import Diagnostics

L, N = 8.0, 16


class FakeWave:
    def __init__(self, psi, multiplicity):
        self.psi, self.multiplicity = psi, multiplicity

    def calculate_density(self):  # same definition as Wave_function.calculate_density
        return cp.abs(self.multiplicity * self.psi).astype(cp.float64) ** 2


def energies(sim, psi, n):
    diagnostics = Diagnostics.__new__(Diagnostics)
    diagnostics.simulation = sim
    K_flow, U_q, _ = diagnostics._compute_kinetic_energy([FakeWave(psi, n)])
    return float(K_flow), float(U_q)


def close(a, b, tol=1e-10):
    return abs(a - b) <= tol * max(abs(b), 1e-300)


def main():
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=1.0, h=0.01)
    hb, V = float(sim.h_bar_tilde), L ** 3
    x = sim.grids[0]
    k0, k1 = 2 * np.pi * 2 / L, 2 * np.pi * 1 / L

    # 1) plane wave
    A = 1.7
    psi = (A * cp.exp(1j * k0 * x)).astype(cp.complex128)
    res = {n: energies(sim, psi, n) for n in (1, 2)}
    for n, (Kf, Uq) in res.items():
        expected = 0.5 * hb ** 2 * k0 ** 2 * A ** 2 * n ** 2 * V
        assert close(Kf + Uq, expected), f"plane wave n={n}: K_total={Kf + Uq}, expected {expected}"
        assert abs(Uq) < 1e-10 * expected, f"plane wave n={n}: U_quantum={Uq} should be ~0"
    assert close((res[2][0] + res[2][1]) / (res[1][0] + res[1][1]), 4.0, 1e-12), "plane wave: K_total(n=2)/K_total(n=1) != 4"

    # 2) amplitude-modulated wave with a phase gradient
    b = 0.3
    a = 1 + b * cp.cos(k1 * x)
    psi = (a * cp.exp(1j * k0 * x)).astype(cp.complex128)
    int_da2 = b ** 2 * k1 ** 2 / 2 * V                    # int |a'|^2 dV
    int_a2 = (1 + b ** 2 / 2) * V                         # int a^2 dV
    res = {n: energies(sim, psi, n) for n in (1, 2)}
    for n, (Kf, Uq) in res.items():
        assert close(Uq, 0.5 * hb ** 2 * n ** 2 * int_da2), f"U_quantum n={n}: {Uq}"
        assert close(Kf, 0.5 * hb ** 2 * n ** 2 * k0 ** 2 * int_a2), f"K_flow n={n}: {Kf}"
    for i, name in enumerate(("K_flow", "U_quantum")):
        assert close(res[2][i] / res[1][i], 4.0, 1e-12), f"{name}(n=2)/{name}(n=1) = {res[2][i] / res[1][i]}, expected 4"
    # real field: no flow
    psi = a.astype(cp.complex128)
    for n in (1, 2):
        Kf, Uq = energies(sim, psi, n)
        assert abs(Kf) < 1e-9 * Uq, f"real field n={n}: K_flow={Kf} should be ~0 (U_quantum={Uq})"
    print("PASS: kinetic energy, K_flow and U_quantum scale as multiplicity^2")


if __name__ == "__main__":
    main()

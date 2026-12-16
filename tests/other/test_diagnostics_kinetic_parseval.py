"""Check: the kinetic energy / quantum pressure of Diagnostics._compute_kinetic_energy computed by Parseval (2 FFTs per wave function,
sum k^2 |FFT|^2 / N_cells) equals the original gradient formulation (8 FFTs: ifftn(i k psi_k) per axis) to rounding.

psi is a random complex field with a wide spectrum, including the Nyquist planes of an even grid; N even and odd, a multiplicity != 1,
and a 2D grid are covered. The Parseval form is not bitwise equal (different summation order); the bound is 1e-12 relative."""
from pathlib import Path
import contextlib
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Diagnostics_Class import Diagnostics
from schronos.Classes.Simulation_Class import Simulation_Class


class Wave:
    def __init__(self, psi, multiplicity):
        self.psi, self.multiplicity = psi, multiplicity

    def calculate_density(self):
        return cp.abs(self.multiplicity * self.psi) ** 2


def reference_kinetic(sim, waves):
    """The original 8-FFT code (per wave function: K_flow and U_quantum)."""
    dx = np.prod(sim.dx)
    k_space = sim.k_space
    K_flow_total = U_total = 0.0
    for wf in waves:
        rho = wf.calculate_density()
        sqrt_rho = cp.sqrt(rho + 1e-30)
        psi_k = cp.fft.fftn(wf.multiplicity * wf.psi)
        sqrt_rho_k = cp.fft.fftn(sqrt_rho)
        g_psi = cp.zeros_like(rho, dtype=cp.float64)
        g_sqrt = cp.zeros_like(rho, dtype=cp.float64)
        for dim in range(sim.dim):
            g_psi += cp.abs(cp.fft.ifftn(1j * k_space[dim] * psi_k)) ** 2
            g_sqrt += cp.abs(cp.fft.ifftn(1j * k_space[dim] * sqrt_rho_k)) ** 2
        U = 0.5 * sim.h_bar_tilde ** 2 * cp.sum(g_sqrt) * dx
        K_flow_total += 0.5 * sim.h_bar_tilde ** 2 * cp.sum(g_psi) * dx - U
        U_total += U
    return float(K_flow_total), float(U_total)


def main():
    worst = 0.0
    for dim, n in ((3, 16), (3, 15), (2, 24)):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=dim, boundaries=[(-7.0, 7.0)] * dim, N=n, total_time=0.01, h=1e-4)
            sim.initialize_simulation()
        cp.random.seed(5)
        shape = (n,) * dim
        waves = [Wave(cp.random.randn(*shape) + 1j * cp.random.randn(*shape), 1.0),
                 Wave(10.0 * (cp.random.rand(*shape) + 1j * cp.random.rand(*shape)), 3.0)]
        K_ref, U_ref = reference_kinetic(sim, waves)
        K_new, U_new, _ = Diagnostics(sim, sim.propagator, None)._compute_kinetic_energy(waves)
        for name, a, b in (("K_flow", float(K_new), K_ref), ("U_quantum", float(U_new), U_ref)):
            rel = abs(a - b) / max(abs(b), 1e-300)
            worst = max(worst, rel)
            assert rel < 1e-12, f"dim {dim} N {n}: {name} {a} vs reference {b} (relative {rel:.2e})"
    print(f"largest relative difference to the 8-FFT formulation: {worst:.2e}")
    print("PASS: Parseval kinetic energy equals the gradient formulation")


if __name__ == "__main__":
    main()

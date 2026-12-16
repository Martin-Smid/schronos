"""Check: the real-FFT Poisson solver and force grids of Propagator_Class agree with the full-FFT formulas.

The references below are the complex fftn/ifftn formulas written out explicitly (not an import of older code):
    Poisson: Phi_k = -4 pi G (rho - mean)_k / k^2, zero mode 0, Phi = Re ifftn(Phi_k)
    forces:  a_j = Re ifftn(-1j k_j fftn(Phi))
They are compared for dim = 1, 2, 3 and N = 16, 17, 32 (even and odd) on a smooth field and on random noise (relative to the
largest value, 1e-12), plus the analytic harmonic solution of docs/propagator.md.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class

TOL = 1e-12


def make(dim, N):
    sim = Simulation_Class(dim=dim, boundaries=[(-np.pi, np.pi)] * dim, N=N, total_time=0.01, h=1e-3)
    return sim, Propagator_Class(sim)


def reference_poisson(sim, G, density):
    k2 = sum(k ** 2 for k in sim.k_space)
    zero = k2 == 0
    k2[zero] = 1.0
    density_k = cp.fft.fftn((density - cp.mean(density)).astype(cp.complex128))
    potential_k = (-4 * cp.pi * G * density_k) / k2.astype(cp.complex128)
    potential_k[zero] = 0.0
    return cp.fft.ifftn(potential_k).real.astype(cp.float64)


def reference_forces(sim, potential):
    Phi_k = cp.fft.fftn(potential.astype(cp.complex128))
    forces = [cp.fft.ifftn((-1j) * k * Phi_k).real.astype(cp.float64) for k in sim.k_space]
    return forces + [cp.zeros(potential.shape, dtype=cp.float64) for _ in range(3 - len(forces))]


def fields(sim, dim, N):
    g = sim.grids
    smooth = 2.0 + sum(np.cos((j + 1) * g[j]) for j in range(dim)) + 0.5 * np.cos(g[0] + g[dim - 1])
    noise = cp.asarray(np.random.RandomState(N + dim).standard_normal((N,) * dim)) + 3.0
    return {"smooth": cp.asarray(smooth), "noise": noise}


def relative(a, b):
    return float(cp.abs(a - b).max()) / float(cp.abs(b).max())


def check_against_reference():
    for dim in (1, 2, 3):
        for N in (16, 17, 32):
            sim, prop = make(dim, N)
            for name, field in fields(sim, dim, N).items():
                potential = prop.solve_poisson(field)
                assert potential.dtype == cp.float64 and potential.shape == field.shape
                error = relative(potential, reference_poisson(sim, prop.G, field))
                assert error < TOL, f"Poisson dim {dim} N {N} {name}: {error:.2e}"
                forces = prop.compute_force_grids_from_potential(field)
                reference = reference_forces(sim, field)
                for axis in range(3):
                    assert forces[axis].dtype == cp.float64 and forces[axis].shape == field.shape
                    if axis < dim:
                        error = relative(forces[axis], reference[axis])
                        assert error < TOL, f"force dim {dim} N {N} {name} axis {axis}: {error:.2e}"
                    else:
                        assert float(cp.abs(forces[axis]).max()) == 0.0
            print(f"  dim {dim} N {N}: Poisson and forces agree with the full-FFT formulas")


def check_analytic():
    sim, prop = make(3, 32)
    x, y, _ = sim.grids
    rho = 3.0 + 2.0 * cp.cos(x) * cp.cos(2 * y)
    exact = -4 * np.pi * prop.G * 2.0 * cp.cos(x) * cp.cos(2 * y) / 5.0
    error = relative(prop.compute_gravity_potential(rho), exact)
    assert error < TOL, f"analytic Poisson solution: {error:.2e}"
    print(f"  analytic harmonic density: relative error {error:.1e}")


def main():
    check_against_reference()
    check_analytic()
    print("PASS: Poisson solver and force grids agree with the full-FFT reference (dim 1-3, N even and odd)")
    return True


if __name__ == "__main__":
    main()

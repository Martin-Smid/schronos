"""Check: the operators of Propagator_Class against analytic results (N = 16-32, a few seconds).

    1) Poisson solver on rho = rho0 + A cos x cos 2y: Phi = -4 pi G A cos x cos 2y / 5 to 1e-12 (relative), zero mean.
    2) Kinetic propagator on a plane wave: phase -h_bar_tilde k0^2 h / 2, modulus 1; time_factor = 0.5 applied twice = 1.
    3) Force grids a = -grad(Phi) for dim = 1, 2, 3: analytic gradient to 1e-12 (relative), unused components exactly zero.
    4) compute_total_propagator: half step for first_step / last_step, both flags together = one half step (not a quarter).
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


def check_poisson():
    sim, prop = make(3, 32)
    x, y, _ = sim.grids
    rho = 3.0 + 2.0 * cp.cos(x) * cp.cos(2 * y)
    exact = -4 * np.pi * prop.G * 2.0 * cp.cos(x) * cp.cos(2 * y) / 5.0       # k^2 = 1 + 4
    phi = prop.compute_gravity_potential(rho)
    amplitude = float(cp.abs(exact).max())
    error = float(cp.abs(phi - exact).max()) / amplitude
    assert phi.dtype == cp.float64
    assert error < TOL, f"Poisson relative error {error:.2e}"
    assert abs(float(phi.mean())) < TOL * amplitude, f"Phi mean {float(phi.mean()):.2e}"
    assert float(cp.abs(prop.compute_gravity_potential(cp.full_like(rho, 7.0))).max()) < TOL * amplitude
    print(f"  Poisson: relative error {error:.1e}, mean {float(phi.mean()):.1e}")


def check_kinetic():
    L = 20.0
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=32, total_time=0.01, h=1e-3)
    prop = Propagator_Class(sim)
    k0 = 2 * np.pi * 3 / L
    psi0 = cp.exp(1j * k0 * sim.grids[0])
    K = prop.compute_kinetic_propagator()
    ratio = cp.fft.ifftn(cp.fft.fftn(psi0) * K) / psi0
    expected = -sim.h_bar_tilde * k0 ** 2 * sim.h / 2
    assert abs(float(cp.angle(ratio[0, 0, 0])) - expected) < TOL * abs(expected)
    assert float(cp.abs(ratio - ratio[0, 0, 0]).max()) < 1e-13
    assert float(cp.abs(cp.abs(ratio) - 1).max()) < 1e-13
    half = prop.compute_kinetic_propagator(0.5)
    assert float(cp.abs(half * half - K).max()) < 1e-14, "time_factor 0.5 applied twice must equal time_factor 1"
    print(f"  kinetic: phase {expected:.4e}, half-step squared equals the full step")


def check_forces():
    N = 32
    for dim in (1, 2, 3):
        sim, prop = make(dim, N)
        g = sim.grids
        if dim == 1:
            phi = cp.cos(2 * g[0])
            exact = (2 * cp.sin(2 * g[0]),)
        elif dim == 2:
            phi = cp.cos(g[0]) * cp.cos(2 * g[1])
            exact = (cp.sin(g[0]) * cp.cos(2 * g[1]), 2 * cp.cos(g[0]) * cp.sin(2 * g[1]))
        else:
            phi = cp.cos(g[0]) * cp.cos(2 * g[1]) * cp.cos(3 * g[2])
            exact = (cp.sin(g[0]) * cp.cos(2 * g[1]) * cp.cos(3 * g[2]),
                     2 * cp.cos(g[0]) * cp.sin(2 * g[1]) * cp.cos(3 * g[2]),
                     3 * cp.cos(g[0]) * cp.cos(2 * g[1]) * cp.sin(3 * g[2]))
        forces = prop.compute_force_grids_from_potential(phi)
        assert len(forces) == 3
        for axis, force in enumerate(forces):
            assert force.dtype == cp.float64 and force.shape == phi.shape
            if axis < dim:
                scale = float(cp.abs(exact[axis]).max())
                error = float(cp.abs(force - exact[axis]).max()) / scale
                assert error < TOL, f"dim {dim} axis {axis}: relative error {error:.2e}"
            else:
                assert float(cp.abs(force).max()) == 0.0, f"dim {dim} axis {axis} must be exactly zero"
        print(f"  force grids dim {dim}: analytic gradient, unused components zero")


def check_total_propagator():
    sim, prop = make(3, 16)
    h, hbt = prop.h, prop.h_bar_tilde
    V = cp.random.RandomState(0).standard_normal((16,) * 3)
    full = cp.exp(-1j * h * V / hbt)
    half = cp.exp(-1j * (h / 2) * V / hbt)
    for flags, reference in (({}, full), ({"first_step": True}, half), ({"last_step": True}, half),
                             ({"first_step": True, "last_step": True}, half)):
        P = prop.compute_total_propagator(density=None, gravity_potential=V, **flags)
        assert P.dtype == cp.complex128
        assert float(cp.abs(P - reference).max()) < 1e-14, f"flags {flags}"
    P = prop.compute_total_propagator(density=None, gravity_potential=V, time_factor=0.5)
    assert float(cp.abs(P - cp.exp(-1j * (h * 0.5) * V / hbt)).max()) < 1e-14
    P_half = prop.compute_total_propagator(density=None, gravity_potential=V, first_step=True)
    assert float(cp.abs(P_half * P_half - full).max()) < 1e-14
    print("  total propagator: half step for first/last, both flags = one half step, time_factor scales dt")


def main():
    check_poisson()
    check_kinetic()
    check_forces()
    check_total_propagator()
    print("PASS: Propagator_Class operators agree with the analytic results")


if __name__ == "__main__":
    main()

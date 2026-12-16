"""Check: Propagator_Class takes h_bar_tilde from its own copy in every method, and keeps the Poisson denominator real.

1) After construction sim.h_bar_tilde is changed; the kinetic, static and total propagators and the self-interaction potential
   must all still use the value the propagator copied (they used to mix the copy and the live simulation value).
2) _poisson_denominator is float64 (it is real) and solve_poisson gives bit for bit the result of the same steps with a complex
   denominator.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np
from types import SimpleNamespace

from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class

N = 16


def main():
    sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=N, total_time=0.01, h=1e-3)
    prop = Propagator_Class(sim)
    shape = (N,) * 3
    cp.random.seed(0)
    rho = cp.random.rand(*shape)
    psi = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)

    # 2) real denominator, same bits as with a complex one
    assert prop._poisson_denominator.dtype == cp.float64, f"denominator dtype {prop._poisson_denominator.dtype}, expected float64"
    density_k = cp.fft.rfftn((rho - cp.mean(rho)).astype(cp.float64))
    potential_k = (-4 * cp.pi * prop.G * density_k) / prop._poisson_denominator.astype(cp.complex128)
    potential_k[prop._poisson_zero] = 0.0
    reference = cp.fft.irfftn(potential_k, s=rho.shape)
    assert cp.array_equal(prop.solve_poisson(rho), reference), "real denominator changed the Poisson solution"
    print("  denominator float64, Poisson solution bitwise equal to the complex-denominator version")

    # 1) one source of h_bar_tilde
    hbt = prop.h_bar_tilde
    sim.h_bar_tilde = 2.0 * hbt                      # changed after construction; the propagator must not see it
    zero = cp.zeros(shape)
    total = prop.compute_total_propagator(rho, psi=psi, gravity_potential=zero + 1.0)
    expected = cp.exp((-1j * sim.h * (zero + 1.0)) / hbt, dtype=cp.complex128)
    assert cp.array_equal(total, expected), "compute_total_propagator does not use the propagator's own h_bar_tilde"
    kinetic = prop.compute_kinetic_propagator()
    k2 = sum(k ** 2 for k in sim.k_space)
    assert cp.array_equal(kinetic, cp.exp(((-1j * (sim.h / 2) * k2) * hbt), dtype=cp.complex128)), "kinetic propagator changed"
    static = prop.compute_static_potential_propagator(lambda s: 1.0 + 0.0 * s.grids[0], 1)
    assert cp.array_equal(static, cp.exp(-1j * sim.h * (1.0 + 0.0 * sim.grids[0]) / hbt, dtype=cp.complex128)), "static propagator changed"
    sim.self_int_model, sim.self_int_g, sim.self_int_lambda = 1, 0.37, 0.5
    v_int = prop.compute_self_interaction_potential(psi)
    assert cp.array_equal(v_int, 0.37 * cp.abs(psi) ** 2), "kerr potential must be g |psi|^2 (own density, real)"
    sim.self_int_model = 2
    kappa = prop._ispin_kappa()
    expected = sim.self_int_lambda * hbt ** 3 / (4 * sim.mass_s * sim.c)
    assert abs(kappa / expected - 1.0) < 1e-12, f"ispin kappa {kappa} does not use the propagator's own h_bar_tilde ({expected})"
    # scalar field: the vector kick with kappa equals the Kerr kick with g = -3 kappa
    wave = SimpleNamespace(psi=psi.copy())
    dt = 0.5 * hbt / (3 * abs(kappa) * float(cp.abs(psi).max()) ** 2)          # a phase of order one
    prop.apply_ispin_kick([wave], dt)
    assert float(cp.abs(wave.psi - psi * cp.exp(-1j * dt * (-3 * kappa) * cp.abs(psi) ** 2 / hbt)).max()) < 1e-12, "scalar ispin kick != kerr(-3 kappa)"
    print("  kinetic, static, total propagator and self-interaction use the propagator's own h_bar_tilde")
    print("PASS: one source of h_bar_tilde, real Poisson denominator")


if __name__ == "__main__":
    main()

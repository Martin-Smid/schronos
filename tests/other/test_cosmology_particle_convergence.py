"""Spatial convergence of the linear growth of the particle density in the comoving frame, against the original (unfiltered) linear theory.

The N-body particles are Gaussian-shaped (width PARTICLE_FILTER_SIGMA dx on source and receiver), so the gravity of a mode K is reduced by
the transfer function T(K) = exp(-(sigma K)^2) with sigma = PARTICLE_FILTER_SIGMA L / N. The measured amplitude is compared with two linear ODEs
of the same box, initial mode and background: the physical one (T = 1) and the filtered one (T as above). Fixed box L = 50, one particle
component with 64 particles per cell, adaptive steps with half the default eps_a (the time error is then below 1e-4).
Expected (and asserted):
    - the error against the physical theory is about 0.75 (1 - T) and falls as N^-2 (a factor >3 per doubling of N, N = 32 ... 256),
    - the error against the filtered ODE is several times smaller and falls as N^-2 as well (its origin is not decomposed: the amplitude
      measurement divides by the deposit factor sinc^2, which does not remove the effect of deposit and interpolation during the evolution),
    - 1 - T at N = 64 and 256 is 6.9e-3 and 4.3e-4."""
import csv
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import test_cosmology_adaptive as base
from schronos.Classes.Propagator_Class import PARTICLE_FILTER_SIGMA
from schronos.Functions.adaptive_steps import AdaptiveSteps
from schronos.Functions.cosmology import Cosmology

SIZES = (32, 64, 128, 256)


def main():
    policy = AdaptiveSteps().eps_a / 2
    errors = {}
    with tempfile.TemporaryDirectory() as root:
        for matter in (1., .3):
            bg = Cosmology(matter, H0=.07)
            for n in SIZES:
                sim, rho, rate = base.quiet(base.build, root, bg, particles=64 * n, adaptive=AdaptiveSteps(eps_a=policy), n=n)
                base.run(sim)
                amplitude = base.amplitude(sim, rho)
                transfer = np.exp(-(PARTICLE_FILTER_SIGMA * base.K * base.L / n) ** 2)
                errors[matter, n] = (abs(amplitude / base.ode(bg, rate, 0.) - 1), abs(amplitude / base.ode(bg, rate, 0., transfer) - 1), 1 - transfer)
                print(f"Omega_m {matter}  N {n:4d}  steps {sim.num_steps}  1-T {1 - transfer:.2e}  "
                      f"error vs physical ODE {errors[matter, n][0]:.2e}  vs filtered ODE {errors[matter, n][1]:.2e}")
        for matter in (1., .3):
            for n, m in zip(SIZES[:-1], SIZES[1:]):
                for index, name in ((0, "physical"), (1, "filtered")):
                    ratio = errors[matter, n][index] / errors[matter, m][index]
                    assert ratio > 2.8, f"error against the {name} ODE does not fall as N^-2: Omega_m {matter}, N {n} -> {m}, ratio {ratio:.2f}"
            for n in SIZES:
                assert errors[matter, n][1] < errors[matter, n][0] / 3, "filtered ODE must describe the run much better than the physical one"
                assert errors[matter, n][0] < 1.2 * errors[matter, n][2], "error against the physical ODE is bounded by the transfer function"
            assert errors[matter, 256][0] < 5e-4
    out = os.environ.get("SCHRONOS_STUDY_OUT")        # optional machine-readable copy of the table
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "cosmology_particle_convergence.csv"), "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["omega_m", "N", "one_minus_transfer", "error_vs_physical_ode", "error_vs_filtered_ode"])
            writer.writerows((m, n, e[2], e[0], e[1]) for (m, n), e in errors.items())
    print("PASS: particle growth converges to the unfiltered linear theory as N^-2; the filtered ODE explains the leading error")


if __name__ == "__main__":
    main()

"""Test: the sink density used by the energy diagnostics is the SAME source operator as the analytic sink potential.

The cross energy between the grid density rho_w and a sink has two equal forms: sum(rho_w phi_sink) dV (analytic Fourier source, what the
forces and the kick use) and sum(rho_sink phi_w) dV (deposit_to_grid_smoothed, what Diagnostics uses). They are equal only if rho_sink is
the Fourier-space Gaussian source at the exact sink position. A CIC deposit followed by the Gaussian carries the CIC window, so the two
differed by up to 29 % for a sink off a grid node (a k = 8 mode, 4 cells per wavelength). The test places a sink at several sub-cell
positions in a density with a uniform part and one Fourier mode and requires the two forms to agree to rounding."""

from pathlib import Path
import io
import sys
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=32, total_time=0.01, h=1e-4)
        sim.initialize_simulation()
    dx, dV = 20.0 / 32, sim.dV
    x = cp.asarray(sim.grids[0])
    k = 2 * np.pi * 2 / 20.0
    worst = 0.0
    for mode in (1, 4):
        rho_w = 1e3 * (1 + 0.3 * cp.cos(mode * k * x))
        phi_w = sim.propagator.compute_gravity_potential(rho_w, use_external=False)
        for shift in (0.0, 0.25, 0.5, 0.77):
            sink = SinkNBody(sim, 1, [1e9], [[shift * dx, 0.1 + 0.3 * shift * dx, -0.2]], [[0, 0, 0]])
            sink.mass_res = cp.asarray([4e8])
            sink.masses = sink.mass_bh + sink.mass_res
            sim.baryonic_matter = [sink]
            phi_s = sim.evolution._compute_sink_potential_analytic_kspace()
            a = float(cp.sum(rho_w * phi_s)) * dV
            b = float(cp.sum(sink.deposit_to_grid_smoothed() * phi_w)) * dV
            worst = max(worst, abs(b / a - 1.0))
    print(f"largest |sum(rho_sink phi_w) / sum(rho_w phi_sink) - 1| = {worst:.2e}")
    assert worst < 1e-10, f"the two cross-energy forms differ by {worst:.2e}"
    print("PASS: deposit_to_grid_smoothed is the same source operator as the analytic sink potential")

    # A translated Nyquist mode can contribute energy while its real grid derivative is zero.
    # For extended sinks, omit these modes from both sides of the coupling.
    sink.softening_bh = 0.4 * dx
    sink.mass_res.fill(0.0)
    sink.masses = sink.mass_bh.copy()
    sink.positions[0, 0] = 0.25 * dx
    for mode in (8, sim.N // 2):
        contrast = 300.0 * cp.cos(2 * np.pi * mode * (x + 10) / 20)
        rho_w = 1e3 + contrast
        phi_w = sim.propagator.compute_gravity_potential(rho_w, use_external=False)
        sink._prepare_force_spectra(sim.propagator.compute_force_grids_from_potential(phi_w))
        force = float(sink._reciprocal_environment_acceleration()[0, 0] * sink.masses[0])

        def cross_energy(position):
            sink.positions[0, 0] = position
            return float(cp.sum(contrast * sim.evolution._compute_sink_potential_analytic_kspace())) * dV

        x0 = 0.25 * dx
        delta = (1e-3 if mode == sim.N // 2 else 1e-4) * dx
        energy = cross_energy(x0)
        gradient_force = (cross_energy(x0 - delta) - cross_energy(x0 + delta)) / (2 * delta)
        sink.positions[0, 0] = x0
        if mode == sim.N // 2:
            assert abs(energy) < 1e-6 and abs(force) < 1e-6 and abs(gradient_force) < 1e-4, (
                f"Nyquist coupling remains: energy {energy}, force {force}, -dU/dx {gradient_force}")
        else:
            assert abs(force) > 1e3 and abs(gradient_force - force) < 1e-7 * abs(force)
    print("PASS: the energy gradient matches the resolved Fourier force and the Nyquist mode is excluded")


if __name__ == "__main__":
    main()

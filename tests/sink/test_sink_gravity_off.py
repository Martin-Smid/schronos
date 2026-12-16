"""Check: with use_gravity=False the analytic sink potential acts on nothing.

It enters psi (bh_propagator in the kick), the force on particles and gas (phi_total) and the energy diagnostics (W_s_self,
W_cross) through Evolution._compute_sink_potential_analytic_kspace / _compute_gravity_fields, so those must return zero.
    1) the sink potential and both fields from _compute_gravity_fields are exactly zero with use_gravity=False,
       and non-zero with use_gravity=True (the set-up is not trivially zero),
    2) a test particle at rest next to a heavy sink does not move with use_gravity=False (and does with True),
    3) W_s_self and W_cross of the diagnostics are zero with use_gravity=False.
Sink-sink pair forces and pair-energy bookings (two sinks) are covered by test_sink_pair_gravity_off.py."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

import cupy as cp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

L = 10.0
N_GRID = 16
H = 1.0e-3
STEPS = 5


def build(root, use_gravity):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N_GRID, total_time=STEPS * H, h=H,
                               use_gravity=use_gravity, use_sponge=False, output_root=root)
        sim.add_baryons(SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e9], initial_positions=[[0.0, 0.0, 0.0]],
                                  initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=0.5))
        particle = Baryons(simulation=sim, N_particles=1, total_mass=1.0, init_profile="uniform")
        particle.positions = cp.asarray([[1.5, 0.0, 0.0]])
        particle.velocities = cp.zeros((1, 3))
        particle.invalidate_density_cache()
        sim.add_baryons(particle)
        sim.initialize_simulation()
    return sim, particle


def main():
    tmp = tempfile.mkdtemp(prefix="sink_gravity_off_")
    try:
        moved = {}
        for use_gravity in (True, False):
            sim, particle = build(tmp, use_gravity)
            evo = sim.evolution
            density = evo._compute_total_density([])
            phi_gravity, phi_sink = evo._compute_gravity_fields(density)
            peak = float(cp.abs(phi_sink).max())
            print(f"use_gravity={use_gravity}: max|phi_sink| = {peak:.3e}, max|phi_grav| = {float(cp.abs(phi_gravity).max()):.3e}")
            with redirect_stdout(io.StringIO()):
                values = evo.diagnostics.compute_energy([], density)
            w_parts = [abs(float(w)) for w in evo.diagnostics.W_parts[1:]]
            with redirect_stdout(io.StringIO()):
                evo.evolve([], save_every=STEPS, diagnostics_every=STEPS)
            moved[use_gravity] = float(cp.abs(particle.velocities).max())
            print(f"  W_s_self, W_cross = {w_parts}; particle speed after {STEPS} steps: {moved[use_gravity]:.3e}")
            if use_gravity:
                assert peak > 0.0 and moved[True] > 0.0, "set-up: the sink must pull the particle with gravity on"
            else:
                assert peak == 0.0, "use_gravity=False: the sink potential must be zero"
                assert float(cp.abs(phi_gravity).max()) == 0.0
                assert moved[False] == 0.0, "use_gravity=False: the particle must not feel the sink"
                assert w_parts == [0.0, 0.0], "use_gravity=False: no sink gravitational energy in the diagnostics"
        print("PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

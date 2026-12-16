"""Check self-force and total internal force for periodic spectral gravity with CIC."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons


def main():
    with TemporaryDirectory() as root:
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-5., 5.)] * 3,
            N=32,
            total_time=.001,
            h=.001,
            order_of_evolution=2,
            use_gravity=True,
            static_potential=None,
            save_max_vals=False,
            m_s=2.5e-22,
            use_sponge=False,
            self_int=False,
            output_root=root,
        )
        particles = Baryons(
            simulation=sim,
            N_particles=256,
            total_mass=5e6,
            init_profile="uniform",
        )
        sim.add_baryons(particles)
        sim.initialize_simulation()
        dx = 10. / sim.N

        def accelerations(x):
            particles.positions = cp.asarray(x, dtype=cp.float64)
            particles.invalidate_density_cache()
            phi = sim.propagator.solve_poisson(particles.deposit_to_grid())
            forces = sim.propagator.compute_force_grids_from_potential(phi)
            return cp.asnumpy(particles._interpolate_force_trilinear(*forces))

        for point in [[.23*dx, .41*dx, .76*dx], [4.99, -4.97, 1.03]]:
            a = accelerations([point])
            assert np.linalg.norm(a) < 1e-12 * sim.G * particles.m_particle / dx**2
        a = accelerations(np.random.default_rng(1).normal(2., .8, size=(256,3)))
        scale = np.linalg.norm(a, axis=1).sum()
        assert scale > 0
        assert np.linalg.norm(a.sum(axis=0)) < 1e-12 * scale
        print("PASS: periodic CIC self-force and total internal force")


if __name__ == "__main__":
    main()

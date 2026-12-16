"""Check: unfiltered force grids are built only when something reads them.
Particles read the filtered grids (ForceGrids.for_particles()); the unfiltered ones are read by gas only (sinks use the environment grids). Before
this optimisation the three inverse FFTs of the unfiltered grids ran for every force evaluation whenever particles were attached.
    1) compute_force_grids_from_potential(phi, plain=False): 3 irfftn less than plain=True; for_particles() is bitwise the same; iterating or indexing
       the particle-only object raises instead of returning wrong data,
    2) Evolution step with Baryons only: every force call of the step uses plain=False; with a Fluid attached the total-force calls use plain=True,
    3) the particle state after a step is the same with and without the unfiltered grids (up to the rounding scatter of the atomic CIC deposit)."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Evolution_Class import Evolution_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class

N = 16


def build(root, gas=False):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=N, total_time=1.0, h=1e-3, use_gravity=True, use_units=True,
                               use_sponge=False, output_root=root)
        cp.random.seed(2)
        sim.add_baryons(Baryons(simulation=sim, N_particles=200, total_mass=1e8, init_profile="uniform"))
        if gas:
            ones = cp.ones((N,) * 3)
            sim.add_baryons(Fluid(simulation=sim, rho=1e-3 * ones, vx=0 * ones, vy=0 * ones, vz=0 * ones, cs=1.0, tcool=None))
        sim.initialize_simulation()
    sim.evolution.num_steps = 10 ** 6
    return sim


def counted(function):
    calls = {"irfftn": 0}
    original = cp.fft.irfftn

    def spy(*args, **kwargs):
        calls["irfftn"] += 1
        return original(*args, **kwargs)

    cp.fft.irfftn = spy
    try:
        function()
    finally:
        cp.fft.irfftn = original
    return calls["irfftn"]


def step(sim):
    with redirect_stdout(io.StringIO()):
        sim.evolution._perform_evolution_step([], sim.evolution._compute_total_density([]), 1, False)


def main():
    with TemporaryDirectory() as root:
        sim = build(root)
        prop, bodies = sim.propagator, sim.baryonic_matter[0]
        phi = prop.compute_gravity_potential(prop.smooth_particle_density([bodies.deposit_to_grid()]))
        full = prop.compute_force_grids_from_potential(phi, plain=True)
        lean = prop.compute_force_grids_from_potential(phi, plain=False)
        n_full = counted(lambda: (prop.compute_force_grids_from_potential(phi, plain=True).for_particles()))
        n_lean = counted(lambda: (prop.compute_force_grids_from_potential(phi, plain=False).for_particles()))
        assert n_full - n_lean == 3, f"expected 3 inverse FFTs less, got {n_full} -> {n_lean}"
        assert all(bool(cp.array_equal(a, b)) for a, b in zip(full.for_particles(), lean.for_particles())), "particle grids changed"
        for access in (lambda: list(lean), lambda: lean[0]):
            try:
                access()
            except RuntimeError:
                continue
            raise AssertionError("the particle-only force grids returned data")
        print(f"  1) irfftn per force evaluation: {n_full} -> {n_lean}; particle grids bitwise equal; reading the missing grids raises")

        seen = []
        original = Propagator_Class.compute_force_grids_from_potential

        def spy(self, potential, plain=True):
            seen.append(plain)
            return original(self, potential, plain)

        Propagator_Class.compute_force_grids_from_potential = spy
        try:
            step(sim)
            assert seen and not any(seen), f"Baryons only: unfiltered grids were requested {seen}"
            seen.clear()
            gas_sim = build(root, gas=True)
            step(gas_sim)
            assert seen and all(seen), f"with gas the unfiltered grids must be built {seen}"
        finally:
            Propagator_Class.compute_force_grids_from_potential = original
        print("  2) Evolution step: plain=False with particles only, plain=True with a Fluid attached")

        lean_sim, full_sim = build(root), build(root)
        Evolution_Class._plain_forces_needed, saved = (lambda self: True), Evolution_Class._plain_forces_needed
        try:
            step(full_sim)
        finally:
            Evolution_Class._plain_forces_needed = saved
        step(lean_sim)
        a, b = lean_sim.baryonic_matter[0].velocities, full_sim.baryonic_matter[0].velocities
        difference = float(cp.abs(a - b).max() / cp.abs(a).max())
        assert difference < 1e-13, f"particle velocities differ by {difference:.1e}"
        print(f"  3) velocities after one step with / without the unfiltered grids differ by {difference:.1e}")
    print("PASS: unfiltered force grids are built only for gas; particle forces unchanged")


if __name__ == "__main__":
    main()

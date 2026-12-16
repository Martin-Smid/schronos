"""Check: with add_external_density only the callers that solve Poisson for the simulation's density use it (B1).

add_external_density(rho_ext) replaces the density that sources gravity in the kick. Three callers solve Poisson for a
DIFFERENT field and must not receive the potential of rho_ext:
    1) Evolution_Class._book_sponge_energy: Poisson of the density change delta (E_diss_sponge_total),
    2) Diagnostics._compute_potential_energy: W of the supplied density (W_self, W_total).
Each result is computed without and with an external density on the same state; they must be bitwise equal.
The gas refresh potential_update(d_rho) built by Evolution_Class._set_gas_potential is the opposite case: it must keep
using the external density like the kick (otherwise the gas would feel two different potentials in one step); its d_rho
is ignored then (documented in docs/propagator.md, Unverified).
"""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def build(root):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-6.0, 6.0)] * 3, N=16, total_time=0.01, h=1e-3, use_sponge=True,
                               output_root=root)
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[3.0, 0, 0], st_deviations=[0.5] * 3,
            momenta=[2.0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7))
        sim.initialize_simulation()
    return sim


class Fluid:
    """Stand-in: Evolution_Class._set_gas_potential recognises a gas system by the class name."""


def main():
    tmp = tempfile.mkdtemp(prefix="external_density_callers_")
    try:
        sim = build(tmp)
        evolution, prop = sim.evolution, sim.propagator
        wave_functions = sim.wave_functions
        total_density = evolution._compute_total_density(wave_functions)
        gravity_potential = prop.compute_gravity_potential(total_density)
        d_rho = 0.1 * total_density
        rho_ext = cp.roll(total_density, 4, axis=1) * 3.0 + 1.0                    # clearly different from the density

        def sponge():
            sim.E_diss_sponge_total = 0.0
            evolution._book_sponge_energy(wave_functions, 5.0, total_density, gravity_potential)
            return sim.E_diss_sponge_total

        def gas_update():
            gas = Fluid()
            sim.baryonic_matter = [gas]
            evolution._set_gas_potential(gravity_potential, total_density, cp.zeros_like(total_density))
            forces, phi = gas.potential_update(d_rho)
            sim.baryonic_matter = []
            return cp.stack([*forces, phi])

        def energy():
            return cp.stack([cp.asarray(v) for v in evolution.diagnostics._compute_potential_energy(wave_functions, total_density, 0.0)])

        with redirect_stdout(io.StringIO()):
            reference = (sponge(), gas_update(), energy())
            sim.add_external_density(rho_ext)
            assert float(cp.abs(prop.compute_gravity_potential(total_density) - gravity_potential).max()) > 1e-6, \
                "the external density must change the kick potential (test setup)"
            with_external = (sponge(), gas_update(), energy())

        assert reference[0] != 0.0, f"the sponge must remove some energy (test setup), got {reference[0]}"
        failures = []
        if with_external[0] != reference[0]:
            failures.append(f"E_diss_sponge_total uses the external density: {with_external[0]!r} vs {reference[0]!r}")
        expected_phi = evolution._baryon_environment(prop.solve_poisson(rho_ext, use_external=False))     # sink potential is zero here
        assert not bool(cp.array_equal(reference[1][-1], expected_phi)), "test setup: the external potential must differ"
        if not bool(cp.array_equal(with_external[1][-1], expected_phi)):
            failures.append("gas potential_update does not use the external density (the kick does)")
        if not bool(cp.array_equal(with_external[2], reference[2])):
            failures.append("Diagnostics W uses the external density")
        assert not failures, "; ".join(failures)
        print("PASS: sponge bookkeeping and potential energy ignore the external density, the gas refresh follows the kick")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

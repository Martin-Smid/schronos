"""Check: solve_poisson can be told to use its own argument although an external density is set (B1).

add_external_density(rho) makes the kick use rho as the source of gravity (default behaviour, kept). The same
Poisson solver also serves fields that are not the total density (e.g. the density change of one step); for those the
caller passes use_external=False and the argument is used.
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


def main():
    sim = Simulation_Class(dim=3, boundaries=[(-np.pi, np.pi)] * 3, N=16, total_time=0.01, h=1e-3)
    prop = Propagator_Class(sim)
    x, y, _ = sim.grids
    rho_arg = 1.0 + cp.cos(x)
    rho_ext = 1.0 + cp.cos(2 * y)
    phi_arg = prop.solve_poisson(rho_arg)
    phi_ext = prop.solve_poisson(rho_ext)
    assert float(cp.abs(phi_arg - phi_ext).max()) > 1e-6

    sim.add_external_density(rho_ext)
    # default: the external density replaces the argument (kick behaviour, unchanged)
    assert bool(cp.array_equal(prop.solve_poisson(rho_arg), phi_ext))
    assert bool(cp.array_equal(prop.compute_gravity_potential(rho_arg), phi_ext))
    # use_external=False: the argument is used
    assert bool(cp.array_equal(prop.solve_poisson(rho_arg, use_external=False), phi_arg)), \
        "use_external=False must solve for the argument, not for the external density"
    assert bool(cp.array_equal(prop.compute_gravity_potential(rho_arg, use_external=False), phi_arg))
    print("PASS: solve_poisson uses the external density by default and its argument with use_external=False")


if __name__ == "__main__":
    main()

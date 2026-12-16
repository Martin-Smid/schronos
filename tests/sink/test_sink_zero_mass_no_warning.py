"""Check: SinkNBody._reciprocal_environment_acceleration does not raise numpy RuntimeWarnings for a sink of zero total mass
(mass_bh = mass_res = 0). The reservoir weight mass_res / masses is only needed when a reservoir with a different softening is
present; evaluating it unconditionally on the host divided 0 by 0 and failed under warnings.simplefilter("error")."""
from pathlib import Path
import contextlib
import io
import sys
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=16, total_time=0.01, h=1e-4)
        sim.initialize_simulation()
    cp.random.seed(3)
    rho = 1e3 * (1 + 0.3 * cp.random.rand(16, 16, 16))
    force_grids = sim.propagator.compute_force_grids_from_potential(sim.propagator.compute_gravity_potential(rho, use_external=False))
    sink = SinkNBody(sim, 2, [1e9, 5e8], [[0.3, -1.1, 2.2], [-4.0, 3.3, 0.7]], [[0, 0, 0]] * 2, softening_length=0.7, smooth_force=True)
    sink._prepare_force_spectra(force_grids)
    sink.mass_bh = cp.asarray([0.0, 5e8])
    sink.mass_res = cp.asarray([0.0, 1e8])
    sink.masses = sink.mass_bh + sink.mass_res
    sink.softening_cusp = 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        acc = sink._reciprocal_environment_acceleration()
    assert cp.all(cp.isfinite(acc[1])), "the massive sink must have a finite acceleration"
    print("PASS")


if __name__ == "__main__":
    main()

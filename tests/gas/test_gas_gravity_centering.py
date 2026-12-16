"""Temporal refinement, energy closure and odd-step restart with self-gravity."""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class


def solve(steps):
    with TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=2,
            boundaries=[(0., 1.)] * 2,
            N=16,
            total_time=0.04,
            h=0.04 / steps,
            order_of_evolution=2,
            use_gravity=True,
            use_sponge=False,
            save_max_vals=False,
            use_units=False,
            output_root=root,
        )
        x, y = cp.indices((16, 16)) * cp.pi / 8
        # Include longitudinal modes so the normal velocity slopes do not
        # start identically zero at the limiter's non-differentiable point.
        gas = Fluid(
            simulation=sim,
            rho=1 + .12 * cp.sin(x + .31) + .08 * cp.cos(y - .27),
            vx=.2 + .05 * cp.cos(y) + .08 * cp.sin(x + .25),
            vy=.1 * cp.sin(x) + .06 * cp.cos(y + .29),
            cs=1.,
            tcool=None,
        )
        sim.add_baryons(gas)
        sim.initialize_simulation()

        def energy():
            phi = sim.propagator.solve_poisson(gas.rho)
            return float(cp.sum(gas.E + .5 * gas.rho * phi)) * sim.dV

        initial = energy()
        sim.evolve(save_every=3 if steps == 8 else steps, diagnostics_every=steps)
        assert gas._sweep_count == steps
        assert gas.E_guard_injected == 0.
        assert abs(energy() - initial) < 2e-13 * abs(initial)
        if steps == 8:
            path = Path(sim.snapshot_directory) / "checkpoints/step_00000003/manifest.json"
            resumed = Simulation_Class.from_checkpoint(str(path))
            resumed.resume()
            for field in ("rho", "vx", "vy", "E"):
                cp.testing.assert_array_equal(getattr(gas, field), getattr(resumed.baryonic_matter[0], field))
        return cp.asnumpy(gas.rho)


def main():
    a, b, c = [solve(n) for n in (8, 16, 32)]
    order = np.log2(np.linalg.norm(a-b) / np.linalg.norm(b-c))
    print(f"gas density order {order:.4f}")
    assert 1.8 < order < 2.2
    print("PASS: self-gravity convergence, energy and bitwise restart")


if __name__ == "__main__":
    main()

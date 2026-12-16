"""Restart a non-symmetric 2D gas flow after odd and even hydro steps."""

import io
import json
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class


def check_restart(substeps=1, **scheme):
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=2, boundaries=[(0., 1.)] * 2, N=32, total_time=0.004, h=0.001,
                               use_gravity=False, use_sponge=False, use_units=False, output_root=tmp,
                               order_of_evolution=2, save_max_vals=False)
        x, y = cp.indices((32, 32)) * cp.pi / 16
        gas = Fluid(sim, rho=1 + .1 * cp.sin(x + 2*y), vx=.2 * cp.cos(y), vy=.1 * cp.sin(x), **scheme)
        sim.add_baryons(gas)
        sim.evolve(save_every=1, diagnostics_every=1)
        checkpoints = Path(sim.snapshot_directory) / "checkpoints"
        for step in (1, 2):
            mid = Simulation_Class.from_checkpoint(str(checkpoints / f"step_{step:08d}" / "manifest.json"))
            restored = mid.baryonic_matter[0]
            assert restored._sweep_count == step * substeps, (step, restored._sweep_count)
            for key in ("sweep_order", "riemann_solver", "time_integrator", "limiter"):
                assert getattr(restored, key) == getattr(gas, key), key
            mid.resume()
            assert restored._sweep_count == gas._sweep_count
            for key in ("rho", "vx", "vy", "vz", "E"):
                cp.testing.assert_array_equal(getattr(restored, key), getattr(gas, key), err_msg=f"{step=} {key}")

        # Older manifests contain no scheme or sweep count.
        manifest = checkpoints / "step_00000001" / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("sweep_count", "sweep_order", "riemann_solver", "time_integrator", "limiter"):
            del data["components"][0]["metadata"][key]
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            legacy = Simulation_Class.from_checkpoint(str(manifest)).baryonic_matter[0]
        assert any("Legacy gas checkpoint" in str(w.message) for w in caught)
        assert legacy._sweep_count == 0 and legacy.riemann_solver == Fluid.riemann_solver


def main():
    # Force three CFL substeps per global step to catch use of the global step as the sweep count.
    check_restart(substeps=3, cfl=.016)
    check_restart(sweep_order="fixed", riemann_solver="rusanov", time_integrator="euler", limiter="minmod")
    print("PASS: gas restart matches uninterrupted evolution after odd and even steps for both schemes")


if __name__ == "__main__":
    main()

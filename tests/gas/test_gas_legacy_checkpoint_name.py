"""A checkpoint written under the pre-release class name NBodyGas still loads as Fluid and resumes bitwise."""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import schronos
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class


def main():
    assert schronos.Fluid is Fluid
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=2,
            boundaries=[(0., 1.)] * 2,
            N=32,
            total_time=0.004,
            h=0.001,
            use_gravity=False,
            use_sponge=False,
            use_units=False,
            output_root=tmp,
            order_of_evolution=2,
            save_max_vals=False,
        )
        x, y = cp.indices((32, 32)) * cp.pi / 16
        gas = Fluid(sim, rho=1 + .1 * cp.sin(x + 2 * y), vx=.2 * cp.cos(y), vy=.1 * cp.sin(x))
        sim.add_baryons(gas)
        sim.evolve(save_every=1, diagnostics_every=1)
        step_dir = Path(sim.snapshot_directory) / "checkpoints" / "step_00000002"
        manifest = step_dir / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        component = data["components"][0]
        assert component["type"] == "Fluid" and component["file"].endswith("_Fluid.npz"), component
        # Rewrite the checkpoint exactly as a pre-rename run stored it.
        legacy_file = component["file"].replace("_Fluid.npz", "_NBodyGas.npz")
        (step_dir / component["file"]).rename(step_dir / legacy_file)
        component["type"], component["file"] = "NBodyGas", legacy_file
        manifest.write_text(json.dumps(data), encoding="utf-8")

        restored_sim = Simulation_Class.from_checkpoint(str(manifest))
        restored = restored_sim.baryonic_matter[0]
        assert type(restored) is Fluid, type(restored)
        restored_sim.resume()
        assert restored._sweep_count == gas._sweep_count
        for key in ("rho", "vx", "vy", "vz", "E"):
            cp.testing.assert_array_equal(getattr(restored, key), getattr(gas, key), err_msg=key)
    print("PASS: legacy NBodyGas checkpoint loads as Fluid and resumes bitwise identically")


if __name__ == "__main__":
    main()

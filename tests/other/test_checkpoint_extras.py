"""Check: two details of the checkpoint contents.

    1) static_potential is stored ONCE per run (<run>/static_potential.npy, the manifest names it relative to the run folder, as for the
       psi snapshots), not in every checkpoint, and writing a checkpoint does not call the user's function again. A checkpoint of the old
       layout (static_potential.npy inside the checkpoint folder, manifest key static_potential_file) still loads.
    2) SinkNBody.E_diss_uldm_total is stored with the component: after resume of a run with sink_accretion_uldm the booked energy continues
       (E_diss and E_tot_cons of the resumed run end where the uninterrupted run ends).
    3) Fluid.E_guard_injected is stored with the component (a checkpoint of the old layout without it loads with 0.0, and a stale
       rho_ref key is ignored)."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions import checkpointing

BOX, N, H = 8.0, 16, 1.0e-3
CALLS = {"n": 0}


def well(sim):
    CALLS["n"] += 1
    x, y, z = sim.grids
    return 0.5 * 50.0 * (x ** 2 + y ** 2 + z ** 2) * 1.0e-2


def make(root, steps, static=None):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=steps * H, h=H, use_sponge=False,
                               static_potential=static, output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
    return sim


def check_static_potential_once(tmp):
    sim = make(tmp, 20, well)
    with redirect_stdout(io.StringIO()):
        sim.evolve(save_every=5, diagnostics_every=20)
    run = Path(sim.snapshot_directory)
    steps = sorted((run / "checkpoints").glob("step_*"))
    assert len(steps) >= 4
    assert not list((run / "checkpoints").glob("step_*/static_potential.npy")), "static_potential.npy must not be in every checkpoint"
    assert (run / "static_potential.npy").is_file(), "static_potential.npy must be in the run folder"
    for step in steps:
        manifest = json.loads((step / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["static_potential_run_file"] == "static_potential.npy"

    calls = CALLS["n"]
    with redirect_stdout(io.StringIO()):
        checkpointing.save_checkpoint(sim, sim.wave_functions, sim.evolution.scribe, 20, 0.02, 5, 20)
    assert CALLS["n"] == calls, "save_checkpoint must not call the static_potential function"

    with redirect_stdout(io.StringIO()):
        loaded = Simulation_Class.from_checkpoint(str(steps[1]))          # no function passed
    field = loaded.static_potential(loaded)
    assert np.array_equal(cp.asnumpy(field), cp.asnumpy(cp.real(well(sim)))), "the stored field must be the potential"

    # old layout: the file inside the checkpoint folder and the old manifest key
    old = steps[2]
    shutil.copy(run / "static_potential.npy", old / "static_potential.npy")
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    del manifest["static_potential_run_file"]
    manifest["static_potential_file"] = "static_potential.npy"
    (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "static_potential.npy").rename(run / "static_potential.moved")
    with redirect_stdout(io.StringIO()):
        loaded = Simulation_Class.from_checkpoint(str(old))
    assert loaded.static_potential is not None, "the old layout must still load"
    (run / "static_potential.moved").rename(run / "static_potential.npy")
    print("PASS: static_potential is stored once per run, the old layout still loads")


def check_uldm_energy_after_resume(tmp):
    keep = SinkNBody.uldm_cross_section_scale, SinkNBody.bondi_local
    try:
        steps = 10
        sim = make(tmp, steps)
        sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e9], initial_positions=[[0.0, 0.0, 0.0]],
                         initial_velocities=[[0.0, 0.0, 0.0]])
        sim.add_baryons(sink)
        eps = float(sink.softening_bh)
        k_base = 16.0 * np.pi * (sim.G * 1.0e9 / sim.c ** 2) ** 2 * sim.c
        SinkNBody.uldm_cross_section_scale = 0.05 / (k_base * (2.0 * np.pi * eps ** 2) ** -1.5 * H)    # K W dt ~ 0.05 per step
        sim.sink_accretion = True
        sim.sink_accretion_uldm = True
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=5, diagnostics_every=5)
        full = pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")
        assert full.E_diss.iloc[-1] != 0, "the test needs a booked absorption"
        run = Path(sim.snapshot_directory)
        with redirect_stdout(io.StringIO()):
            resumed = Simulation_Class.from_checkpoint(str(run / "checkpoints" / "step_00000005"))
            resumed.resume()
        part = pd.read_csv(Path(resumed.snapshot_directory) / "energy.csv")
        for column in ("E_diss", "E_tot_cons"):
            a, b = float(full[column].iloc[-1]), float(part[column].iloc[-1])
            assert abs(a - b) <= 1.0e-6 * abs(a), f"{column} after resume: {b:.9e} vs uninterrupted {a:.9e}"
        print("PASS: E_diss_uldm_total survives a checkpoint (resume continues E_diss and E_tot_cons)")
    finally:
        SinkNBody.uldm_cross_section_scale, SinkNBody.bondi_local = keep


def check_gas_guard_energy(tmp):
    sim = make(tmp, 2)
    gas = Fluid(simulation=sim, rho=cp.ones((N,) * 3), cs=0.1, name="gas")
    gas.E_guard_injected = 3.5e7
    directory = Path(tmp) / "gas_component"
    directory.mkdir()
    data = checkpointing._save_component(directory, 0, gas)
    restored = checkpointing._restore_component(sim, directory, data)
    assert restored.E_guard_injected == 3.5e7, f"E_guard_injected lost in the checkpoint: {restored.E_guard_injected}"
    del data["metadata"]["E_guard_injected"]                  # checkpoint written before the field existed
    data["metadata"]["rho_ref"] = 1.0                         # and one that still carries the removed rho_ref
    restored = checkpointing._restore_component(sim, directory, data)
    assert restored.E_guard_injected == 0.0
    print("PASS: Fluid.E_guard_injected survives a checkpoint (old checkpoints load with 0.0)")


def main():
    tmp = tempfile.mkdtemp(prefix="checkpoint_extras_test_")
    try:
        check_static_potential_once(tmp)
        check_uldm_energy_after_resume(tmp)
        check_gas_guard_energy(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

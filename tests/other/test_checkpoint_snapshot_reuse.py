"""Test: a checkpoint does not store a second copy of psi when the same state is already saved as a snapshot.

At every save step the Scribe writes wf_<i>_snapshot_at_time_<t>.npy and the checkpoint needs the same psi. The checkpoint
manifest then refers to the snapshot by its file name, relative to the run folder (no absolute path, so a run folder can be
moved between machines), instead of writing checkpoints/step_*/wave_<i>.npy.

Checks
    1) checkpoints written at save steps have no wave_*.npy and the manifest names the snapshot file,
    2) from_checkpoint loads psi from that snapshot (bitwise equal to the snapshot),
    3) resume() from an intermediate checkpoint gives bitwise the same final psi as the uninterrupted run,
    4) the manifest holds no absolute path for psi,
    5) a checkpoint written without snapshot files (the old layout, wave_<i>.npy) still loads."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions.checkpointing import save_checkpoint

H = 1.0e-3
NUM_STEPS = 10


def build(output_root):
    sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=NUM_STEPS * H, h=H, order_of_evolution=2,
                           use_gravity=True, use_sponge=False, m_s=2.5e-22, output_root=output_root)
    sim.add_wave_vector(Wave_vector_class(
        packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0], st_deviations=[0.5, 0.5, 0.5],
        simulation=sim, mass=1, omega=1, momenta=[0, 0, 0], spin=0, desired_soliton_mass=5.0e7, random_seed=1))
    return sim


def main():
    tmp = tempfile.mkdtemp(prefix="ckpt_snapshot_test_")
    log = io.StringIO()
    try:
        with redirect_stdout(log):
            sim = build(tmp)
            sim.evolve(save_every=5, diagnostics_every=5)
        run = Path(sim.snapshot_directory)
        reference = cp.asnumpy(sim.combined_psi[0].psi)
        steps = sorted((run / "checkpoints").glob("step_*"))
        assert len(steps) == 2, f"expected checkpoints at steps 5 and 10, found {[s.name for s in steps]}"

        for step in steps:                                                                           # 1) and 4)
            assert not list(step.glob("wave_*.npy")), f"{step.name} still holds its own copy of psi"
            manifest = json.loads((step / "manifest.json").read_text(encoding="utf-8"))
            entry = manifest["waves"][0]
            assert entry.get("snapshot", "").startswith("wf_0_snapshot_at_time_"), f"no snapshot reference in {entry}"
            assert Path(entry["snapshot"]).name == entry["snapshot"], "the snapshot must be a bare file name, not a path"
            assert (run / entry["snapshot"]).is_file()

        with redirect_stdout(log):                                                                   # 2)
            loaded = Simulation_Class.from_checkpoint(steps[0])
        snapshot = np.load(run / json.loads((steps[0] / "manifest.json").read_text())["waves"][0]["snapshot"])
        assert np.array_equal(cp.asnumpy(loaded.wave_functions[0].psi), snapshot), "psi loaded from the snapshot differs"

        with redirect_stdout(log):                                                                   # 3)
            loaded.resume(save_every=5, diagnostics_every=5)
        assert np.array_equal(cp.asnumpy(loaded.combined_psi[0].psi), reference), "resume gave a different final psi"

        with redirect_stdout(log):                                                                   # 5)
            old_style = save_checkpoint(simulation=sim, wave_functions=sim.combined_psi, scribe=sim.evolution.scribe,
                                        current_step=3, current_time=3 * H, save_every=5, diagnostics_every=5)
            assert (old_style.parent / "wave_0.npy").is_file(), "without snapshot files the old layout must be written"
            again = Simulation_Class.from_checkpoint(old_style)
        assert np.array_equal(cp.asnumpy(again.wave_functions[0].psi), reference)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: checkpoints refer to the snapshot of psi instead of copying it; load, resume and the old layout work")


if __name__ == "__main__":
    main()

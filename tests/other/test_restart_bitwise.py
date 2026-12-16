"""Test: a run resumed from its mid-run checkpoint is BITWISE identical to the uninterrupted run for a deterministic configuration
(gravity on, ULDM psi + one sink with ULDM absorption, no N-body particles). Compared with np.array_equal: psi, sink state.
N-body particles are excluded on purpose: their CIC deposit uses atomicAdd, whose summation order is not fixed, so even two
uninterrupted runs differ at rounding level; that configuration is tested with scale-aware tolerances in test_restart_particles.py
(measured in study_restart_reproducibility.py: 10 uninterrupted runs, 10 restarts). Also reported (not asserted): the energy.csv rows at the final step."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

H, K = 0.001, 10                                                     # time step, steps before the checkpoint (total 2K)


def build(tmp, particles=False):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=32, total_time=2 * K * H, h=H, use_sponge=False, output_root=tmp)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        if particles:
            cp.random.seed(5)
            sim.add_baryons(Baryons(sim, 50, 1.0e6, init_profile="hernquist", scale_radius=1.0, center=(0.5, 0.0, 0.0), vel_sigma=0.1))
        sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e9], initial_positions=[[1.0, 0.5, -0.5]],
                         initial_velocities=[[0.0, 0.0, 0.0]])
        sim.add_baryons(sink)
    sim.sink_accretion = True
    sim.sink_accretion_uldm = True
    k0 = 16.0 * np.pi * sim.G ** 2 * 1.0e18 / sim.c ** 3
    sink.uldm_cross_section_scale = 1.0e-3 / (k0 * (2.0 * np.pi * float(sink.softening_bh) ** 2) ** -1.5 * H)
    return sim


def quiet(function):
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function()


def state(sim):
    out = {"psi": cp.asnumpy(sim.wave_functions[0].psi)}
    for i, b in enumerate(sim.baryonic_matter):
        for name in ("positions", "velocities", "masses", "mass_bh", "mass_res", "mass_bh_pending", "mass_res_pending", "velocity_pending"):
            if hasattr(b, name):
                out[f"{type(b).__name__}.{name}"] = cp.asnumpy(getattr(b, name))
    return out


def save_evidence(diffs):
    """Save max|a - b| per compared quantity (PNG + CSV, tests/other/results/); evidence only, nothing asserted here."""
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    names = list(diffs)
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(names) + 2))
    ax.plot([diffs[n] for n in names], range(len(names)), "o", label="max |continuous - resumed|")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xscale("symlog", linthresh=1e-30)
    ax.set_xlim(-1e-30, 1e-6)
    ax.axvline(0.0, color="gray", ls=":", label="0 = bitwise identical")
    for i, n in enumerate(names):
        ax.annotate("0" if diffs[n] == 0.0 else f"{diffs[n]:.1e}", (diffs[n], i), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_xlabel("max |a - b| (symlog axis, code units of each quantity)")
    ax.set_title("Restart test: resumed run vs uninterrupted run")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "restart_bitwise.png", dpi=120)
    plt.close(fig)
    pd.DataFrame({"quantity": names, "max_abs_diff": [diffs[n] for n in names]}).to_csv(out / "restart_bitwise.csv", index=False)


def main():
    tmp = tempfile.mkdtemp(prefix="restart_bitwise_")
    try:
        sim = build(tmp)
        quiet(lambda: sim.evolve(save_every=K, diagnostics_every=K))
        run_dir = Path(sim.snapshot_directory)
        ref = state(sim)
        assert float(sim.baryonic_matter[-1].mass_bh[0]) > 1.0e9, "sink absorbed nothing: the test would prove little"

        mid = quiet(lambda: Simulation_Class.from_checkpoint(str(run_dir / "checkpoints" / f"step_{K:08d}" / "manifest.json")))
        quiet(mid.resume)
        res = state(mid)

        bad, diffs = [], {}
        for name, a in ref.items():
            b = res[name]
            equal = a.shape == b.shape and np.array_equal(a, b)
            diff = 0.0 if equal else float(np.abs(a - b).max())
            diffs[name] = diff
            print(f"  {name:32s} {'bitwise identical' if equal else f'DIFFERS, max abs diff {diff:.3e} (ref max {np.abs(a).max():.3e})'}")
            if not equal:
                bad.append(name)

        save_evidence(diffs)
        full = pd.read_csv(run_dir / "energy.csv").iloc[-1]
        part = pd.read_csv(Path(mid.snapshot_directory) / "energy.csv").iloc[-1]
        for column in full.index:
            if full[column] != part[column]:
                print(f"  energy.csv[{column}] final row differs: {full[column]!r} vs {part[column]!r} (informational)")

        assert not bad, f"resume is not bitwise identical: {bad}"
        print("PASS: resumed run == uninterrupted run bitwise (psi, sink)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

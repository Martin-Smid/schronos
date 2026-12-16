"""Check: the energy that the sponge removes from psi is booked in E_diss, so E_tot_cons stays conserved.

A kicked soliton leaves the box through the sponge (N = 48, 1.2 Gyr, about 20 s on a GPU).
    1) use_sponge=True: E_tot_cons drifts by less than MAX_DRIFT of its start value (it was -1.3e-3 before the bookkeeping),
       the E_diss column (sponge only, no sinks here) is positive at the end and never decreases,
    2) use_sponge=False: nothing is booked (E_diss stays 0), as before,
    3) resume from a mid-run checkpoint continues the booked sum: the last E_diss of the resumed run equals the one of the
       uninterrupted run."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

MAX_DRIFT = 3.0e-4          # worst relative deviation of E_tot_cons; measured 1.9e-4 (0.8e-4 without sponge, 1.3e-3 without the bookkeeping)
STEPS, H = 480, 0.0025


def build(use_sponge, root):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-12.0, 12.0)] * 3, N=48, total_time=STEPS * H, h=H, use_sponge=use_sponge,
                               output_root=root)
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0], st_deviations=[0.5] * 3,
            momenta=[15.0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7))
    return sim


def energy(sim):
    return pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")


def main():
    tmp = tempfile.mkdtemp(prefix="sponge_energy_test_")
    try:
        sim = build(False, tmp)
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=STEPS // 2, diagnostics_every=10)
        free = energy(sim)
        assert (free.E_diss == 0).all(), "without the sponge nothing may be booked"

        sim = build(True, tmp)
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=STEPS // 2, diagnostics_every=10)
        e = energy(sim)
        drift = abs(e.E_tot_cons.iloc[-1] - e.E_tot_cons.iloc[0]) / abs(e.E_tot_cons.iloc[0])
        worst = (e.E_tot_cons - e.E_tot_cons.iloc[0]).abs().max() / abs(e.E_tot_cons.iloc[0])
        print(f"sponge on: final drift {drift:.2e}, worst {worst:.2e}, E_diss at the end {e.E_diss.iloc[-1]:.3e}")
        assert worst < MAX_DRIFT, f"E_tot_cons drifts by {worst:.2e} with the sponge"
        assert e.E_diss.iloc[-1] > 0 and (np.diff(e.E_diss.values) >= -1e-6 * e.E_diss.iloc[-1]).all(), "E_diss must grow"

        run = sim.snapshot_directory
        checkpoint = sorted(p.name for p in (Path(run) / "checkpoints").glob("step_*"))[0]
        with redirect_stdout(io.StringIO()):
            resumed = Simulation_Class.from_checkpoint(str(Path(run) / "checkpoints" / checkpoint))
            resumed.resume()
        r = energy(resumed)
        assert abs(r.E_diss.iloc[-1] - e.E_diss.iloc[-1]) <= 1e-9 * abs(e.E_diss.iloc[-1]), \
            f"resume lost the booked sponge energy: {r.E_diss.iloc[-1]:.6e} vs {e.E_diss.iloc[-1]:.6e}"
        print("PASS: the sponge energy is booked in E_diss, E_tot_cons holds, resume keeps the sum")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

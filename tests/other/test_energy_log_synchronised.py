"""The logged E_total must be evaluated for a psi synchronised with the end of the step.

The order-2 scheme fuses the interior half kicks, so the stored psi lacks the closing half kick exp(-i h/2 phi/hbar_tilde). The density (and W)
does not depend on that phase, but the kinetic energy does, and the error is O(h) for a flowing state. Before the fix the logged E_total of a
flowing state drifted with order ~1 in h; with the half kick applied to a copy of psi before the energy is evaluated the drift is O(h^2)
(measured offline against jaxion/PyUltraLight, tests/ULDM/crosscode_energy_diag_run.py). Evolution itself is not changed.
Checks (N = 32, self-gravity, two solitons approaching each other at +-5 kpc/Gyr, i.e. a flowing state; a single boosted soliton
has a zero net energy flux and does not show the O(h) term, so it cannot detect the missing kick; h = 4e-3, 2e-3, 1e-3):
  * the mean order of max|E - E0|/|E0| over the interior steps is >= 1.5 (measured 0.8 before the fix, ~2 after);
  * the drift at h = 1e-3 is < 1e-5 (measured 1.2e-3 before the fix, 4.6e-7 after).
Run from the repository root:  python tests/other/test_energy_log_synchronised.py"""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

M_SOL, M_EV, N, BOX, T = 53_090_064.0, 2.5e-22, 32, 10.0, 0.12
X0, V0 = 3.0, 5.0                                  # half separation [kpc], approach speed of each soliton [kpc/Gyr]
PROFILE = "schronos/solitons/GroundState(1).dat"


def drift(h):
    steps = int(round(T / h))
    sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=2,
                           use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False
    for sign in (-1, 1):
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=PROFILE, means=[sign * X0, 0, 0], st_deviations=[0.5] * 3,
                                              momenta=[-sign * V0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=M_SOL, random_seed=1))
    sim.evolve(save_every=steps, diagnostics_every=1)
    df = pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")
    shutil.rmtree(sim.snapshot_directory)
    e = df["E_total"].to_numpy()
    scale = abs(e[0])
    interior = np.abs(e[:-1] - e[0]).max() / scale          # steps whose psi needs the synchronisation
    return interior


def main():
    hs = [4e-3, 2e-3, 1e-3]
    d = [drift(h) for h in hs]
    orders = [np.log2(d[i] / d[i + 1]) for i in range(len(d) - 1)]
    for h, v in zip(hs, d):
        print(f"h = {h:.0e}: max |E - E0| / |E0| over interior steps = {v:.3e}")
    print("orders:", ", ".join(f"{o:.2f}" for o in orders))
    assert np.mean(orders) >= 1.5, f"logged energy converges with mean order {np.mean(orders):.2f} < 1.5: the closing half kick is missing in the diagnostics"
    assert d[-1] < 1e-5, f"logged energy drift {d[-1]:.2e} at h = {hs[-1]:.0e} is too large (the closing half kick is missing in the diagnostics)"
    print("PASS")


if __name__ == "__main__":
    main()

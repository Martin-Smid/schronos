"""Time-step convergence of the soliton: h in (0.1, 0.01, 0.001) Gyr, fixed N = 64, total time 5 Gyr.
h is above the stability advice on purpose (the split-step scheme is unitary).
Run from the repository root:  python tests/ULDM/convergence_h.py [h ...]
Output: tests/ULDM/results/convergence_h_<h>.csv, convergence_h.png (git-ignored)."""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, T = 53_090_064.0, 2.5e-22, 64, 5.0
Hs = [float(a) for a in sys.argv[1:]] or [0.1, 0.01, 0.001]

for H in Hs:
    STEPS = round(T / H)
    sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=N, total_time=STEPS * H, h=H,
                           order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False

    wave_vector = Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat",
                                    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
                                    mass=1, omega=1, spin=0, desired_soliton_mass=M_SOL)
    sim.add_wave_vector(wave_vector)
    sim.evolve(save_every=STEPS, diagnostics_every=max(1, STEPS // 50))

    pd.read_csv(Path(sim.snapshot_directory) / "energy.csv").to_csv(OUT / f"convergence_h_{H}.csv", index=False)
    shutil.rmtree(sim.snapshot_directory)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for H in sorted((float(p.stem.split("_")[-1]) for p in OUT.glob("convergence_h_*.csv")), reverse=True):
    df = pd.read_csv(OUT / f"convergence_h_{H}.csv")
    ax[0].plot(df["time"], (df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0]), label=f"h={H}")
    ax[1].plot(df["time"], 2 * df["K_total"] / df["W"].abs(), label=f"h={H}")
ax[0].set(xlabel="t [Gyr]", ylabel="(E - E0) / |E0|", title="Energy drift")
ax[1].set(xlabel="t [Gyr]", ylabel="2K / |W|", title="Virial ratio")
for a in ax:
    a.grid(True)
    a.legend()
fig.tight_layout()
fig.savefig(OUT / "convergence_h.png", dpi=150)

# Test (thresholds ~3x above measured values, see printed numbers).
# h = 0.1 is above the stability limit: only required to be worse than h = 0.01.
drift = {}
for H in Hs:
    df = pd.read_csv(OUT / f"convergence_h_{H}.csv")
    drift[H] = ((df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0])).abs().max()
    print(f"h={H}: max|dE/E0| = {drift[H]:.3e}")
if 0.001 in drift:
    assert drift[0.001] < 2e-4, drift[0.001]
if 0.01 in drift:
    assert drift[0.01] < 1e-2, drift[0.01]
if 0.001 in drift and 0.01 in drift:
    assert drift[0.001] < drift[0.01]
if 0.1 in drift and 0.01 in drift:
    assert drift[0.1] > drift[0.01]
print("PASS")

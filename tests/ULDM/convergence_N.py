"""Resolution convergence of the soliton: N in (32, 64, 128, 256), fixed h = 0.01 Gyr, 500 steps.
h is above the stability advice on purpose (the split-step scheme is unitary).
Run from the repository root:  python tests/ULDM/convergence_N.py [N ...]
Output: tests/ULDM/results/convergence_N_<N>.csv, convergence_N.png (git-ignored)."""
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
M_SOL, M_EV, H = 53_090_064.0, 2.5e-22, 0.01
STEPS = int(os.environ.get("STEPS", 500))        # e.g. STEPS=50 for a quick smoke run
Ns = [int(a) for a in sys.argv[1:]] or [32, 64, 128, 256]

for N in Ns:
    sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=N, total_time=STEPS * H, h=H,
                           order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False

    wave_vector = Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat",
                                    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
                                    mass=1, omega=1, spin=0, desired_soliton_mass=M_SOL)
    sim.add_wave_vector(wave_vector)
    sim.evolve(save_every=STEPS, diagnostics_every=10)

    pd.read_csv(Path(sim.snapshot_directory) / "energy.csv").to_csv(OUT / f"convergence_N_{N}.csv", index=False)
    shutil.rmtree(sim.snapshot_directory)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for N in sorted(int(p.stem.split("_")[-1]) for p in OUT.glob("convergence_N_*.csv")):
    df = pd.read_csv(OUT / f"convergence_N_{N}.csv")
    ax[0].plot(df["time"], (df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0]), label=f"N={N}")
    ax[1].plot(df["time"], 2 * df["K_total"] / df["W"].abs(), label=f"N={N}")
ax[0].set(xlabel="t [Gyr]", ylabel="(E - E0) / |E0|", title="Energy drift")
ax[1].set(xlabel="t [Gyr]", ylabel="2K / |W|", title="Virial ratio")
for a in ax:
    a.grid(True)
    a.legend()
fig.tight_layout()
fig.savefig(OUT / "convergence_N.png", dpi=150)

# Test (thresholds ~3x above measured values, see printed numbers)
drift, Ef = {}, {}
for N in Ns:
    df = pd.read_csv(OUT / f"convergence_N_{N}.csv")
    drift[N] = ((df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0])).abs().max()
    Ef[N] = df["E_total"].iloc[-1]
    print(f"N={N}: max|dE/E0| = {drift[N]:.3e}, E_final = {Ef[N]:.8e}")
for N in Ns:
    if N >= 64:                       # N = 32 only reported
        assert drift[N] < 1e-2, (N, drift[N])
if 128 in Ef and 256 in Ef:
    rel = abs(Ef[256] / Ef[128] - 1)
    print(f"E_final(256) vs E_final(128): {rel:.3e}")
    assert rel < 1e-3, rel
print("PASS")

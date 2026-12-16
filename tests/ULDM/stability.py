"""Soliton stability: isolated ground state (no BH), N = 64, 1000 steps.
Run from the repository root:  python tests/ULDM/stability.py
Output: tests/ULDM/results/stability.csv, stability.png (git-ignored).
Note: the logged W is periodic (mean density removed), so 2K/|W| = 1.20 at L = 20 kpc and not 1;
an isolated-space W gives 1.00 (measured). The virial panel therefore shows the periodic-box value.
Asserts: max|dE/E0| < 2e-4 and relative psi-mass change < 1e-12."""
import os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from schronos.DressedSoliton import solve_physical, write_profile
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

OUT = ROOT / "tests/ULDM/results"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, N, H, STEPS = 53_090_064.0, 2.5e-22, 64, 0.001, 1000

# 1D ground state with M_bh = 0 (free soliton), written as a profile file
profile = solve_physical(M_EV, 0.0, M_SOL)
write_profile(str(OUT / "profile_M_bh_0.dat"), profile)

sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=N, total_time=STEPS * H, h=H,
                       order_of_evolution=2, use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False)

wave_vector = Wave_vector_class(simulation=sim, packet_type=str(OUT / "profile_M_bh_0.dat"),
                                means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
                                mass=1, omega=1, spin=0, desired_soliton_mass=profile["mass"])
sim.add_wave_vector(wave_vector)
mass = lambda: float((abs(sim.wave_functions[0].psi) ** 2).sum())
sim.initialize_simulation()      # builds sim.wave_functions (evolve() does not repeat it)
M0 = mass()
sim.evolve(save_every=STEPS, diagnostics_every=10)
dM = abs(mass() / M0 - 1)

df = pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")
df.to_csv(OUT / "stability.csv", index=False)
shutil.rmtree(sim.snapshot_directory)

t = df["time"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(t, (df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0]))
ax[0].set(xlabel="t [Gyr]", ylabel="(E - E0) / |E0|", title="Energy drift")
ax[1].plot(t, 2 * df["K_total"] / df["W"].abs())
ax[1].set(xlabel="t [Gyr]", ylabel="2K / |W|", title="Virial ratio")
ax[2].plot([t.iloc[0], t.iloc[-1]], [0, dM], "o-")
ax[2].set(xlabel="t [Gyr]", ylabel="|M(t)/M(0) - 1|", title="Mass conservation (start/end only)")
for a in ax:
    a.grid(True)
fig.tight_layout()
fig.savefig(OUT / "stability.png", dpi=150)

# Test: measured max|dE/E0| ~ MEASURED_E, mass change ~ MEASURED_M (thresholds have ~3x margin)
dE = ((df["E_total"] - df["E_total"][0]) / abs(df["E_total"][0])).abs().max()
print(f"max|dE/E0| = {dE:.3e}, |dM/M| = {dM:.3e}, 2K/|W| (periodic W) = {(2 * df['K_total'] / df['W'].abs()).iloc[0]:.3f}")
assert dE < 2e-4, dE
assert dM < 1e-12, dM
print("PASS")

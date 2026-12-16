"""Basic comoving ULDM run: a random density field grows in a flat LCDM background.

Run from the repository root (PowerShell):  python examples\\cosmo_uldm_basic.py
Units: LENGTH_UNIT (default Mpc), Gyr, Msun. Output goes to ./cosmo_out/ (delete it when done).

The default run illustrates the API. Its late-time phase is under-resolved.
Check resolution before interpreting density structure.

Everything you normally change is in the SETUP block. In comoving mode the run length is not
`total_time`/`h`: it is set by the scale factors a_i -> a_f, or equivalently by a cosmic time
RUN_TIME_GYR after a_i (that is the "total time" in the usual sense). The time step is adaptive.
"""
import sys
from pathlib import Path

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions.adaptive_steps import AdaptiveSteps
from schronos.Functions.cosmology import Cosmology

# =============================== SETUP =======================================
# --- box and grid
DIM = 3                  # 1, 2 or 3
N = 256                  # grid points per axis
LENGTH_UNIT = "Mpc"      # length unit of the box and of all outputs (time stays Gyr, mass Msun)
L = 3.                   # comoving box side [LENGTH_UNIT]
# --- background cosmology (flat matter + Lambda)
OMEGA_M = 0.3
H0 = 0.07158985          # [1/Gyr] (= 70 km/s/Mpc)
# --- run length: set A_I and EITHER RUN_TIME_GYR OR A_F (the other one is None)
A_I = 0.03               # start scale factor, a = 1/(1+z); 0.1 is z = 9
RUN_TIME_GYR = None    # total cosmic time to simulate after A_I [Gyr], e.g. 5.0
A_F = 1.0                # end scale factor (1.0 = today); used only if RUN_TIME_GYR is None
# --- dark matter and initial conditions
M_S = 1e-21              # boson mass [eV]
DELTA_I = 0.02           # rms density contrast at A_I
K_SLOPE = -1.5           # delta amplitude ~ k^K_SLOPE (power spectrum ~ k^(2*K_SLOPE))
SEED = 1
# --- time stepping (defaults of AdaptiveSteps; MAX_STEP_TAU caps one step in Gyr of tau, None = no cap)
EPS_A = 0.02             # max d ln a per step
MAX_STEP_TAU = None
# --- output
SAVE_EVERY = 20          # snapshot (+ checkpoint) every this many steps
OUT_ROOT = "cosmo_out"
# ==============================================================================


def make_growing_mode_psi(bg, sim, a_i, delta_rms, slope, seed):
    """Return (psi, delta): psi = sqrt(rho_bar (1+delta)) exp(i phase), phase = growing-mode velocity potential."""
    N, dim, L = sim.N, sim.dim, sim.boundaries[0][1] - sim.boundaries[0][0]
    rho_bar = 3 * bg.Omega_m * bg.H0**2 / (8 * np.pi * sim.G)   # mean comoving density required by the code
    rng = np.random.default_rng(seed)
    kax = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    k2 = sum(k**2 for k in np.meshgrid(*[kax] * dim, indexing="ij"))
    kmag = np.sqrt(k2)
    keep = (kmag > 0) & (kmag < 0.5 * np.pi / (L / N))          # cut at half of Nyquist
    delta = np.fft.ifftn(np.where(keep, np.maximum(kmag, 1e-30) ** slope, 0.) * np.fft.fftn(rng.standard_normal((N,) * dim))).real
    delta -= delta.mean()
    delta *= delta_rms / delta.std()
    delta_k = np.fft.fftn(delta)
    # hbt * laplacian(phase) = -a^2 * dlnD/dt * delta  (growing mode, div p = -a^2 d(delta)/dt)
    rate = bg.H(a_i) * a_i * (bg.D(a_i * 1.00001) - bg.D(a_i / 1.00001)) / (2e-5 * a_i * bg.D(a_i))
    phase_k = np.zeros_like(delta_k)
    phase_k[k2 > 0] = a_i**2 * rate * delta_k[k2 > 0] / (sim.h_bar_tilde * k2[k2 > 0])
    phase = np.fft.ifftn(phase_k).real
    # de Broglie resolution: the phase must change by well below pi per cell, else the velocity is aliased
    per_cell = max(np.abs(np.diff(phase, axis=ax, append=phase.take([0], axis=ax))).max() for ax in range(dim))
    print(f"max phase change per cell in the initial state: {per_cell:.2f} rad (keep it below ~1; reduce DELTA_I or L)")
    return np.sqrt(rho_bar * (1 + delta)) * np.exp(1j * phase), delta, rho_bar


bg = Cosmology(Omega_m=OMEGA_M, H0=H0)
if RUN_TIME_GYR is not None and bg.t(A_I) + RUN_TIME_GYR > bg.t(2.0):
    raise ValueError(f"RUN_TIME_GYR too long: the background is valid up to a = 2, i.e. at most {bg.t(2.0) - bg.t(A_I):.1f} Gyr after A_I")
a_f = A_F if RUN_TIME_GYR is None else float(bg.a(bg.t(A_I) + RUN_TIME_GYR))
print(f"a: {A_I} -> {a_f:.5f}; cosmic time {bg.t(A_I):.3f} -> {bg.t(a_f):.3f} Gyr")

sim = Simulation_Class(DIM, [(0., L)] * DIM, N, cosmology=(bg, A_I, a_f),
                       adaptive=AdaptiveSteps(eps_a=EPS_A, max_step=MAX_STEP_TAU),   # no total_time / h here
                       m_s=M_S, output_root=OUT_ROOT,
                       sim_units={"dUnits": LENGTH_UNIT, "tUnits": "Gyr", "mUnits": "Msun", "eUnits": "eV"})
psi0, delta0, rho_bar = make_growing_mode_psi(bg, sim, A_I, DELTA_I, K_SLOPE, SEED)
w = Wave_vector_class(simulation=sim, packet_type="LHO", means=[0] * DIM, st_deviations=[1] * DIM,
                      momenta=[0] * DIM, spin=0, polarization_coefficients=[1.], polarization_phases=[0.])
w.wave_vector[0].psi = psi0.copy()
sim.add_wave_vector(w)

sim.evolve(save_every=SAVE_EVERY, diagnostics_every=SAVE_EVERY)

delta1 = abs(cp.asnumpy(sim.wave_functions[0].psi)) ** 2 / rho_bar - 1
log = np.genfromtxt(Path(sim.snapshot_directory) / "cosmology.csv", delimiter=",", skip_header=1, usecols=(0, 1, 2, 3, 4))
print(f"steps: {len(log) - 1}, final a = {log[-1, 2]:.6f}, age = {log[-1, 3]:.3f} Gyr")
print(f"rms delta: {delta0.std():.4f} -> {delta1.std():.4f}; linear CDM growth D(af)/D(ai) = {bg.D(a_f) / bg.D(A_I):.3f}")
print(f"output: {sim.snapshot_directory}")

mid = (slice(None), slice(None)) + ((N // 2,) if DIM == 3 else ())   # 2D slice (middle z plane in 3D)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
if DIM > 1:
    for a_, d_, t_ in ((ax[0], delta0, f"delta, a={A_I}"), (ax[1], delta1, f"delta, a={a_f:.3f}")):
        im = a_.imshow(d_[mid].T, origin="lower", extent=[0, L, 0, L], cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        a_.set_title(t_); a_.set_xlabel(f"x [{LENGTH_UNIT}]"); a_.set_ylabel(f"y [{LENGTH_UNIT}]"); fig.colorbar(im, ax=a_)
else:
    ax[0].plot(delta0); ax[1].plot(delta1)
ax[2].plot(log[:, 2], log[:, 4], ".-")
ax[2].set_xlabel("a"); ax[2].set_ylabel("step h [Gyr of tau]"); ax[2].set_yscale("log"); ax[2].set_title("adaptive step")
fig.tight_layout()
fig.savefig("cosmo_uldm_basic.png", dpi=120)
print("saved cosmo_uldm_basic.png")

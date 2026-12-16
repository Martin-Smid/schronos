"""Step 1 of the cross-code L2 benchmark: write the initial condition ONCE per (problem, N) (used unchanged by all three codes).
Needs cupy (our soliton constructor); run from the repository root:  python tests/ULDM/crosscode_L2/make_ic.py <problem> [N ...]
Output: tests/ULDM/results/crosscode_L2_fixed_ic/ic/ic_<problem>_N<N>.npz (psi0 complex128 + hbt, G, L, T, ...), git-ignored.
The soliton constructor draws a random global phase per soliton: it is removed here (a soliton profile is real and positive), so the
initial condition is the same function at every N and the N-scan is meaningful. Momenta are exp(i k x) with k = 2 pi n / L (periodic)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
import numpy as np
import cupy as cp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import l2_common as C

os.chdir(C.ROOT)
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def make_sim(N):
    sim = Simulation_Class(dim=3, boundaries=[(-C.L / 2, C.L / 2)] * 3, N=N, total_time=0.01, h=0.001, order_of_evolution=2,
                           use_gravity=True, m_s=C.M_EV, use_sponge=False, self_int=False, output_root=str(C.RUNDIR))
    sim.strict_time_step = False
    return sim


def one_soliton(N, centre):
    """Real positive soliton profile of mass M_SOL centred at `centre` (global phase removed)."""
    sim = make_sim(N)
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=C.PROFILE, means=list(centre), st_deviations=[0.5] * 3,
                                          momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=C.M_SOL))
    sim.initialize_simulation()
    psi = np.asarray(cp.asnumpy(sim.wave_functions[0].psi), dtype=np.complex128)
    psi *= np.exp(-1j * np.angle(psi.sum()))
    assert np.abs(psi.imag).max() < 1e-6 * np.abs(psi.real).max(), "soliton is not real after the phase removal"
    return psi


def core_radius(psi, N):
    """Half-density radius from a cubic spline of rho along +x through the peak (the peak is on a grid node)."""
    x, c = C.grid(N), N // 2
    rho = np.abs(psi[c:, c, c]) ** 2
    s = CubicSpline(x[c:] - x[c], rho)
    return brentq(lambda r: s(r) - rho[0] / 2, 0, 3.0)


def main(problem, Ns):
    P = C.PROBLEMS[problem]
    for N in Ns:
        sim0 = make_sim(N)
        hbt, G = float(sim0.h_bar_tilde), float(sim0.G)
        X = C.grid(N)[:, None, None]
        meta = dict(problem=problem, N=N, L=C.L, hbt=hbt, G=G, m_ev=C.M_EV, T=P["T"], steps_list=np.array(P["steps"]))
        if problem == "gauss":
            psi0 = C.gauss_exact(N, 0.0, hbt)
        else:
            psi_c = one_soliton(N, (0, 0, 0))
            r_c = core_radius(psi_c, N)
            v_vir = float(np.sqrt(G * C.M_SOL / r_c))
            rho_max = float(np.abs(psi_c).max() ** 2)
            meta.update(r_c=r_c, v_vir=v_vir, rho_max=rho_max, t_dyn=1 / np.sqrt(G * rho_max), mass_single=float(np.sum(np.abs(psi_c) ** 2) * (C.L / N) ** 3))
            if problem == "soliton":
                psi0 = psi_c
            else:
                x0 = C.MERGER_X0
                k = 2 * np.pi * C.KBOOST_N / C.L                 # periodic boost; v = hbt k (about v_vir / 2 per soliton)
                psi_a, psi_b = one_soliton(N, (-x0, 0, 0)), one_soliton(N, (x0, 0, 0))
                psi0 = psi_a * np.exp(1j * k * X) + psi_b * np.exp(-1j * k * X)
                meta.update(x0=x0, v_boost=hbt * k)
        meta["mass0"] = float(np.sum(np.abs(psi0) ** 2) * (C.L / N) ** 3)
        np.savez(C.ic_path(problem, N), psi0=np.asarray(psi0, dtype=np.complex128), **meta)
        print(problem, N, {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in meta.items()}, flush=True)


if __name__ == "__main__":
    problem = sys.argv[1]
    Ns = [int(a) for a in sys.argv[2:]] or list(C.NSCAN_N)
    main(problem, Ns)

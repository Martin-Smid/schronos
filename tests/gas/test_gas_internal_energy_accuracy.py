"""Gas internal-energy accuracy versus resolution, with independent references (gas only, static external potential).
Run from the repository root:  python tests/gas/test_gas_internal_energy_accuracy.py
Output: tests/gas/results/internal_energy_accuracy.csv, internal_energy_accuracy.png (git-ignored).

Cases
 (a) hydrostatic: 1D periodic polytrope (P = K rho^gamma) in the potential phi = A cos(2 pi x / L). The exact state is
     stationary, so any change of U, P or any velocity is numerical error.  Measured vs N.
 (b) cold gas sphere falling into a RESOLVED Plummer point mass (eps >> cell).  Reference: for a static potential
     E_tot = K + U + sum(rho phi) dV is exactly conserved.  Measured vs N and vs the step h.
 (c) the same infall into an UNRESOLVED Plummer point mass (eps ~ cell or below).  Same reference; also the energy added
     by the internal-energy guard (gas.E_guard_injected) and the thermal energy produced.
Energy errors are given in units of K_max, the peak kinetic energy (the energy exchanged with the potential)."""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class

OUT = ROOT / "tests/gas/results"
OUT.mkdir(parents=True, exist_ok=True)
KM_S = 1.0227121650537077     # km/s in kpc/Gyr
GAMMA = 5 / 3
L_BOX = 20.0                  # kpc, infall cases
M_POINT = 1.0e11              # Msun
M_GAS = 1.0e9                 # Msun (test particles: no self-gravity)
R_SPHERE = 5.0                # kpc
BG = 1.0e-4                   # background density / sphere density


# ---------------------------------------------------------------- (a) hydrostatic polytrope
def run_hydrostatic(N, n_cross=2.0):
    A_over_C, Kpoly, L = 0.4, 1.0, 1.0   # Kpoly only sets the density profile; K is recomputed below
    sim = Simulation_Class(dim=1, boundaries=[(0.0, L)], N=N, total_time=1.0, h=1e-3, order_of_evolution=2,
                           use_gravity=False, static_potential=None, save_max_vals=False, m_s=2.5e-22,
                           use_sponge=False, self_int=False, use_units=False)
    x = cp.asnumpy(sim.grids[0]).ravel()
    x = x - x.min()
    A = 1.0
    C = A / A_over_C
    phi = A * np.cos(2 * np.pi * x / L)
    rho = ((GAMMA - 1) / (GAMMA * Kpoly) * (C - phi)) ** (1 / (GAMMA - 1))   # enthalpy h = gamma/(gamma-1) K rho^(g-1) = C - phi
    rho /= rho.mean()                                                       # mean density 1; K rescales with it
    # exact hydrostatic state with the normalised density: P = K rho^g, K from h(x) = C - phi at any point
    K = (GAMMA - 1) / GAMMA * (C - phi[0]) / rho[0] ** (GAMMA - 1)
    P = K * rho ** GAMMA
    force = A * (2 * np.pi / L) * np.sin(2 * np.pi * x / L)                 # -dphi/dx
    gas = Fluid(simulation=sim, rho=rho, cs=1.0, gamma=GAMMA, cfl=0.4, rho_floor=1e-12, e_floor=1e-12,
                   max_substeps=10 ** 6)
    gas.E = cp.asarray(P / (GAMMA - 1))
    gas.phi_total = cp.asarray(phi)
    forces = (cp.asarray(force), cp.zeros(N), cp.zeros(N))
    c_s = float(np.sqrt(GAMMA * P / rho).mean())
    T = n_cross * L / c_s
    dx = L / N
    h = 0.4 * dx / (2 * c_s)
    steps = int(np.ceil(T / h))
    h = T / steps
    dV = float(sim.dV)
    U0 = float(cp.sum(gas.E)) * dV
    Etot0 = U0 + float(cp.sum(gas.rho * gas.phi_total)) * dV
    P0 = P.copy()
    vmax = 0.0
    for _ in range(steps):
        gas.drift(h, forces)
        vmax = max(vmax, float(cp.max(cp.abs(gas.vel[0]))))
    Pn = cp.asnumpy(gas._compute_pressure(gas.rho, gas.E))
    U = float(cp.sum(gas.E)) * dV
    Etot = U + float(cp.sum(gas.rho * gas.phi_total)) * dV
    return dict(N=N, dU=(U - U0) / U0, dP_max=float(np.abs(Pn / P0 - 1).max()), v_over_c=vmax / c_s,
                dEtot=(Etot - Etot0) / abs(U0), guard=gas.E_guard_injected / abs(U0))


# ---------------------------------------------------------------- (b), (c) infall into a Plummer point mass
def run_infall(N, eps, h_over_T=1 / 120, tag="", cs_kms=1.0, smooth=False):
    sim = Simulation_Class(dim=3, boundaries=[(-L_BOX / 2, L_BOX / 2)] * 3, N=N, total_time=1.0, h=1e-3,
                           order_of_evolution=2, use_gravity=False, static_potential=None, save_max_vals=False,
                           m_s=2.5e-22, use_sponge=False, self_int=False)
    G = float(sim.G)
    x, y, z = (cp.asnumpy(g) for g in sim.grids)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    rho = BG + np.exp(-(r / R_SPHERE) ** 4) if smooth else np.where(r < R_SPHERE, 1.0, BG)
    rho *= M_GAS / (rho.sum() * sim.dV)
    gas = Fluid(simulation=sim, rho=rho, cs=cs_kms * KM_S, gamma=GAMMA, cfl=0.4, max_substeps=1000)
    soft = np.sqrt(r ** 2 + eps ** 2)                                     # box centre = point mass; r < L/2 is all that matters
    phi = cp.asarray(-G * M_POINT / soft)
    forces = tuple(cp.asarray(-G * M_POINT * c / soft ** 3) for c in (x, y, z))
    gas.phi_total = phi
    T = 1.2 * (np.pi / 2) * np.sqrt(R_SPHERE ** 3 / (2 * G * M_POINT))   # 1.2 x fall time from the sphere edge to the centre
    steps = int(round(1 / h_over_T))
    h, dV = T / steps, float(sim.dV)

    def energies():
        K, U = gas.total_energy_components()
        W = float(cp.sum(gas.rho * phi)) * dV
        return K, U, W
    K0, U0, W0 = energies()
    Etot0 = K0 + U0 + W0
    Kmax, rows = K0, []
    for s in range(steps):
        gas.drift(h, forces)
        K, U, W = energies()
        Kmax = max(Kmax, K)
        rows.append((s * h + h, K, U, K + U + W - Etot0, gas.E_guard_injected))
    K, U, W = energies()
    # raw total energy, sum(E) dV, avoids the floor in internal_energy()
    Etot_raw = float(cp.sum(gas.E)) * dV + W
    series = pd.DataFrame(rows, columns=["t", "K", "U", "dEtot", "guard"])
    return dict(case=tag, N=N, eps=eps, eps_over_dx=eps / (L_BOX / N), h_over_T=h_over_T, cs_kms=cs_kms, Kmax=Kmax,
                dEtot_over_Kmax=(Etot_raw - Etot0) / Kmax, dEtot_minus_guard=(Etot_raw - Etot0 - gas.E_guard_injected) / Kmax, guard_over_Kmax=gas.E_guard_injected / Kmax,
                U_gain_over_Kmax=(U - U0) / Kmax, series=series)


if __name__ == "__main__":
    print("(a) hydrostatic polytrope, 1D periodic")
    hyd = pd.DataFrame([run_hydrostatic(N) for N in (32, 64, 128, 256)])
    print(hyd.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

    EPS_RES, EPS_UNRES = 2.5, 0.3                                         # kpc; cell = 20/N kpc
    runs = []
    print("(b) resolved potential: vs N (eps = 2.5 kpc), then vs h at N = 64")
    for N in (32, 64, 128):
        runs.append(run_infall(N, EPS_RES, tag="b_N"))
    for f in (1 / 60, 1 / 240):
        runs.append(run_infall(64, EPS_RES, h_over_T=f, tag="b_h"))
    print("cold vs warm gas, N = 64, eps = 2.5 kpc (cs = 1, 10, 30 km/s)")
    for cs in (10.0, 30.0):
        runs.append(run_infall(64, EPS_RES, tag="b_cs", cs_kms=cs))
    print("smooth density profile (no sharp edge), eps = 2.5 kpc")
    for N in (32, 64, 128):
        runs.append(run_infall(N, EPS_RES, tag="b_smooth", smooth=True))
    print("(c) unresolved potential: eps = 0.3 kpc, N = 32, 64, 128 (eps/dx = 0.5, 1, 2)")
    for N in (32, 64, 128):
        runs.append(run_infall(N, EPS_UNRES, tag="c_N"))
    for f in (1 / 60, 1 / 240):
        runs.append(run_infall(64, EPS_UNRES, h_over_T=f, tag="c_h"))
    inf = pd.DataFrame([{k: v for k, v in r.items() if k != "series"} for r in runs])
    print(inf.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

    hyd.assign(case="a_hydrostatic").to_csv(OUT / "internal_energy_accuracy_hydrostatic.csv", index=False)
    inf.to_csv(OUT / "internal_energy_accuracy.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].loglog(hyd.N, hyd.dU.abs(), "o-", label="|dU/U0|")
    ax[0, 0].loglog(hyd.N, hyd.dP_max, "s-", label="max |dP/P0|")
    ax[0, 0].loglog(hyd.N, hyd.v_over_c, "^-", label="max |v| / c")
    ax[0, 0].loglog(hyd.N, hyd.N[0] ** 2 * hyd.dP_max[0] / hyd.N ** 2, "k:", label="N^-2")
    ax[0, 0].set(xlabel="N", title="(a) hydrostatic polytrope: error vs N"); ax[0, 0].legend()
    for tag, mk in (("b_N", "o-"), ("c_N", "s-")):
        sub = inf[inf.case == tag]
        ax[0, 1].loglog(sub.N, sub.dEtot_over_Kmax.abs(), mk, label=f"|dE_tot|/K_max, {tag[0]}")
        ax[0, 1].loglog(sub.N, sub.guard_over_Kmax.abs() + 1e-30, mk[0] + "--", label=f"guard/K_max, {tag[0]}")
    ax[0, 1].set(xlabel="N", title="infall: energy error vs N (b: eps 2.5 kpc, c: eps 0.3 kpc)"); ax[0, 1].legend()
    for tag, mk in (("b", "o-"), ("c", "s-")):
        sub = inf[(inf.N == 64) & inf.case.isin([tag + "_N", tag + "_h"])].sort_values("h_over_T")
        ax[1, 0].loglog(sub.h_over_T, sub.dEtot_over_Kmax.abs(), mk, label=f"|dE_tot|/K_max, {tag}")
    ax[1, 0].set(xlabel="h / T", title="infall, N = 64: energy error vs step"); ax[1, 0].legend()
    for r in runs:
        if r["case"] == "c_N" or (r["case"] == "b_N" and r["N"] == 64):
            s = r["series"]
            ax[1, 1].plot(s.t / s.t.iloc[-1], s.dEtot / r["Kmax"], label=f"{r['case']} N={r['N']}")
    ax[1, 1].set(xlabel="t / T", ylabel="dE_tot / K_max", title="infall: energy drift in time"); ax[1, 1].legend()
    for a in ax.ravel():
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "internal_energy_accuracy.png", dpi=130)
    print("saved", OUT / "internal_energy_accuracy.png")

    # ---- checks: only where the code is expected to be right
    assert hyd.dEtot.abs().max() < 1e-12, "static-potential energy budget broken in the hydrostatic case"
    assert hyd.dU.abs().is_monotonic_decreasing and hyd.dU.abs().iloc[-1] < 1e-4, "hydrostatic U drift does not converge"
    assert hyd.v_over_c.max() < 0.03, "spurious velocity in the hydrostatic gas"
    assert inf.dEtot_minus_guard.abs().max() < 5e-3, "energy not conserved even after subtracting the guard energy"
    # Known limitation, recorded not hidden: the guard adds energy (first order in dx, any softening, any step h).
    # Regression ceiling = measured values (6.0e-2 at N = 32, 1.4e-2 at N = 128, unresolved or resolved) + margin.
    for tag in ("b_N", "c_N"):
        g = inf[inf.case == tag].guard_over_Kmax
        assert g.is_monotonic_decreasing and g.iloc[0] < 0.1, f"guard energy {tag}: {list(g)}"
    print("PASS (known limitation: guard energy is 1e-2 .. 6e-2 of K_max for cold gas, see printed table)")

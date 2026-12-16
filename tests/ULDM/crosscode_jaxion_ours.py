"""Cross-code comparison with jaxion, OUR side: builds the initial condition ONCE (saved as .npy/.npz and fed unchanged to jaxion) and
evolves it with our solver. Measurement script, not a pass/fail test (asserts only guard the set-up).

Cases (pure Schrodinger-Poisson, periodic box L = 20 kpc, no sinks / baryons / gas / self-interaction):
  soliton   : ground state (M = 5.309e7 Msun, m = 2.5e-22 eV) at rest in the box centre
  squeezed  : the same soliton with the profile radius scaled by 0.98 (mass kept; the peak density rises ~ s^-12, so 0.85 was a violent non-linear collapse): breathes, gives a clean oscillation frequency
  merger    : two equal solitons at +-3 r_c (separation 6 r_c), approach speed of each v_c/2 (relative speed = v_c = sqrt(G M / r_c))
  units     : free Gaussian packet (checks hbar~) and a cosine density (checks G), no soliton
Run from the repository root (needs cupy):  python tests/ULDM/crosscode_jaxion_ours.py <case> <N>
Output (git-ignored): tests/ULDM/results/crosscode/jaxion/ic_<case>_N<N>.npz, ours_<case>_N<N>.npz
Snapshots between steps lack the closing half kick of the merged KDK scheme (a pure phase): it is applied here before computing
energies / momentum (density is unaffected)."""
import os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/ULDM"))

import numpy as np
import cupy as cp
from schronos.DressedSoliton import solve_physical, write_profile
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
import crosscode_jaxion_diag as dg

OUT = ROOT / "tests/ULDM/results/crosscode/jaxion"
OUT.mkdir(parents=True, exist_ok=True)
M_SOL, M_EV, L = 53_090_064.0, 2.5e-22, 20.0
SQUEEZE = 0.98
# (H, STEPS, SAVE_EVERY) per case and N; H = 0.5 x jaxion limit dx^2 / (6 hbar~), rounded
PLAN = {("soliton", 64): (1e-3, 2000, 10), ("soliton", 128): (2.5e-4, 4000, 40),
        ("squeezed", 64): (1e-3, 2000, 10), ("squeezed", 128): (2.5e-4, 4000, 40),
        ("merger", 64): (5e-4, 6000, 30), ("merger", 128): (2.5e-4, 12000, 120),
        ("units", 64): (4e-3, 100, 25)}


def make_sim(N, H, steps, gravity=True):
    sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=steps * H, h=H, order_of_evolution=2,
                           use_gravity=gravity, m_s=M_EV, use_sponge=False, self_int=False)
    sim.strict_time_step = False
    return sim


def run_snapshots(sim, save_every, diag_every=None):
    sim.evolve(save_every=save_every, diagnostics_every=diag_every or save_every)
    d = Path(sim.snapshot_directory)
    files = sorted(d.glob("wf_0_snapshot_at_time_*.npy"), key=lambda p: float(p.stem.split("_")[-1]))
    return d, files


def main(case, N):
    H, STEPS, SE = PLAN[(case, N)]
    sim = make_sim(N, H, STEPS)
    hbt, G = float(sim.h_bar_tilde), float(sim.G)
    print(f"case {case} N={N}: hbar~ = {hbt:.9f} kpc^2/Gyr, G = {G:.9e} kpc^3/(Msun Gyr^2), h = {H}, steps = {STEPS}")
    dx = L / N
    meta = dict(L=L, N=N, hbt=hbt, G=G, m_ev=M_EV, M_sol=M_SOL, h=H, steps=STEPS, save_every=SE, T=H * STEPS, case=case,
                jaxion_dt_limit=dx ** 2 / (6 * hbt))

    if case == "units":
        x = -L / 2 + dx * np.arange(N)
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        s0 = 1.0                                          # sigma of the density; psi ~ exp(-r^2 / (4 s0^2))
        psi0 = 1e3 * np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (4 * s0 ** 2)).astype(np.complex128)
        # Poisson check: rho = rho0 (1 + eps cos(2 pi m x / L))
        m_k, eps, rho0 = 2, 0.1, 1e7
        rho_c = rho0 * (1 + eps * np.cos(2 * np.pi * m_k * X / L))
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[1.0] * 3,
                                              momenta=[0, 0, 0], mass=1, omega=1, spin=0))
        sim.initialize_simulation()
        phi_ours = cp.asnumpy(sim.propagator.compute_gravity_potential(cp.asarray(rho_c)))
        sim.use_gravity = False                           # free packet from here on (gravity was needed for the Poisson check)
        sim.wave_functions[0].psi = cp.asarray(psi0)
        d, files = run_snapshots(sim, SE)
        t = np.array([float(p.stem.split("_")[-1]) for p in files])
        sig = []
        for p in files:
            rho = np.abs(np.load(p)) ** 2
            sig.append(np.sqrt(np.sum(rho * X ** 2) / rho.sum()))
        shutil.rmtree(d)
        np.savez(OUT / f"ic_units_N{N}.npz", psi0=psi0, rho_cos=rho_c, k_cos=2 * np.pi * m_k / L, eps=eps, rho0=rho0, s0=s0, **meta)
        np.savez(OUT / f"ours_units_N{N}.npz", t=t, sigma_x=np.array(sig), phi_cos=phi_ours, **meta)
        print("sigma_x(t) ours:", np.array(sig))
        print("analytic       :", s0 * np.sqrt(1 + (hbt * t / (2 * s0 ** 2)) ** 2))
        return

    profile = solve_physical(M_EV, 0.0, M_SOL)
    r_p, phi_p = profile["r"], profile["phi"]
    r_c = float(np.interp(0.5, (phi_p ** 2 / phi_p[0] ** 2)[::-1], r_p[::-1]))       # half-density radius
    v_c = float(np.sqrt(G * M_SOL / r_c))
    X0, V0 = 3 * r_c, 0.5 * v_c
    print(f"soliton: r_c (half density) = {r_c:.4f} kpc, rho_c = {profile['rho_central']:.4e}, v_c = {v_c:.3f} kpc/Gyr, "
          f"merger X0 = {X0:.3f} kpc, V0 = {V0:.3f} kpc/Gyr; omega_file = {profile['omega']:.6f}")
    meta.update(r_c=r_c, v_c=v_c, X0=X0, V0=V0, omega_file=profile["omega"], rho_central=profile["rho_central"])
    prof = dict(profile)
    pfile = OUT / f"profile_{case}.dat"
    if case == "squeezed":
        prof["r"] = np.asarray(profile["r"]) * SQUEEZE
        prof["mass"] = profile["mass"]                    # the code rescales the profile to desired_soliton_mass anyway
    write_profile(str(pfile), prof)
    if case == "merger":
        sets = [(-X0, +V0), (+X0, -V0)]                   # (position, velocity) of each soliton along x
    else:
        sets = [(0.0, 0.0)]
    for pos, vel in sets:
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=str(pfile), means=[pos, 0, 0], st_deviations=[0.5] * 3,
                                              momenta=[vel, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=M_SOL))
    sim.initialize_simulation()
    psi0 = cp.asnumpy(sum(wf.psi for wf in sim.wave_functions) if len(sim.wave_functions) > 1 else sim.wave_functions[0].psi)
    psi0 = np.asarray(psi0, dtype=np.complex128)
    assert len(sim.wave_functions) == 1, "the code must have summed the packets into one field"
    dV = dx ** 3
    mass0 = float(np.sum(np.abs(psi0) ** 2) * dV)
    print(f"IC mass = {mass0:.6e} (two solitons would be {2 * M_SOL:.6e}), rho_max = {np.abs(psi0).max() ** 2:.5e}")
    np.savez(OUT / f"ic_{case}_N{N}.npz", psi0=psi0, positions=np.array([[p, 0, 0] for p, _ in sets]),
             velocities=np.array([[v, 0, 0] for _, v in sets]), mass0=mass0, **meta)

    t_wall = time.time()
    d, files = run_snapshots(sim, SE)
    wall = time.time() - t_wall
    assert len(files) == STEPS // SE + 1, (len(files), STEPS // SE + 1)
    tsnap = [float(p.stem.split("_")[-1]) for p in files]
    assert abs(tsnap[1] - SE * H) < 1e-9 * max(1, SE * H) + 1e-12, tsnap[:3]

    def gen():
        for p in files:
            yield float(p.stem.split("_")[-1]), np.load(p)

    nS = len(files)
    fix = lambda psi, i: dg.half_kick(psi, L, G, hbt, H) if 0 < i < nS - 1 else psi
    res = dg.analyse(gen(), L, hbt, G, psi0, nsnap=nS, fix=fix)
    en = None
    try:
        import pandas as pd
        en = pd.read_csv(d / "energy.csv")
    except Exception as e:                                 # logged energy is only informative
        print("energy.csv not read:", e)
    shutil.rmtree(d)
    extra = {}
    if en is not None:
        extra = dict(log_t=en["time"].to_numpy(), log_E=en["E_total"].to_numpy())
    np.savez(OUT / f"ours_{case}_N{N}.npz", wall=wall, **res, **extra, **meta)
    print(f"ours done: wall {wall:.1f} s, {STEPS} steps -> {wall / STEPS * 1e3:.2f} ms/step; mass drift "
          f"{np.max(np.abs(res['mass'] / res['mass'][0] - 1)):.2e}; E drift {np.max(np.abs(res['E'] / res['E'][0] - 1)):.2e}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))

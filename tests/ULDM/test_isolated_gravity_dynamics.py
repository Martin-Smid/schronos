"""Test: dynamics with the isolated Poisson solver (Simulation_Class.poisson_boundary = 'isolated').
Units: kpc, Msun, Gyr; free soliton M = 5.3e7 Msun, m = 2.5e-22 eV (profile from DressedSoliton.solve_physical).
(c) Stationary soliton in the isolated box (+-10 kpc, N = 64, 1 Gyr): the central density, the mass, the energy
    E = hbar_tilde^2/2 int |grad psi|^2 + 1/2 int rho Phi_iso and the phase rate are checked. The profile file is an isolated solution,
    so the phase rate must equal hbar_tilde * omega_file directly (the periodic box needs the zero-mean shift, see test_soliton_frequency.py).
    Reference: the same soliton in a periodic box twice as large (+-20 kpc, N = 128, the same dx); its central density history is compared.
(d) Two solitons (identical, 5.3e7 Msun each) at +-6 kpc, box +-18 kpc (separation = L/3 = 12 kpc), at rest. The centroid acceleration of
    each half (fit of x_cm(t) over 0.4 Gyr) is compared with the Newtonian G M / d^2: isolated within a few %, periodic (images of the
    partner at distance L - d, mean-density term) clearly off.
Run from the repository root:  python tests/ULDM/test_isolated_gravity_dynamics.py"""
import io, contextlib, glob, os, re, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cupy as cp
import numpy as np
from schronos.DressedSoliton import G, hbar_tilde, solve_physical, write_profile
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

M_SOL, M_EV = 53_090_064.0, 2.5e-22
TMP = Path(tempfile.mkdtemp(prefix="iso_test_"))
profile = solve_physical(M_EV, 0.0, M_SOL)
PROFILE_FILE = str(TMP / "profile.dat")
write_profile(PROFILE_FILE, profile)
HT = hbar_tilde(M_EV)


def run(boundary, half, N, centers, steps, h, save_every):
    """Evolve solitons (added as one wave function, the same spin) at the given centres; returns [(t, psi list)], the simulation."""
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-half, half)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=2,
                               use_gravity=True, m_s=M_EV, use_sponge=False, self_int=False, output_root=str(TMP))
        sim.poisson_boundary = boundary
        for c in centers:
            sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=PROFILE_FILE, means=list(c), st_deviations=[0.5] * 3,
                                                  momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=profile["mass"]))
        sim.evolve(save_every=save_every, diagnostics_every=10 ** 9)
    folder = Path(sim.snapshot_directory)
    found = {}
    for f in glob.glob(str(folder / "wf_*_snapshot_at_time_*.npy")):
        i, t = re.search(r"wf_(\d+)_snapshot_at_time_([0-9.]+)\.npy", f).groups()
        found.setdefault(float(t), {})[int(i)] = np.load(f).astype(np.complex128)
    out = [(t, [found[t][0]]) for t in sorted(found)]
    shutil.rmtree(folder)
    return out, sim


def energy(sim, psi):
    rho = cp.asarray(abs(psi) ** 2)
    k = sim.k_space
    psi_k = cp.fft.fftn(cp.asarray(psi))
    kinetic = 0.5 * HT ** 2 * float(sum(cp.sum(abs(cp.fft.ifftn(1j * kk * psi_k)) ** 2) for kk in k)) * sim.dV
    return kinetic + 0.5 * float(cp.sum(rho * sim.propagator.solve_poisson(rho))) * sim.dV


def soliton_stationary():
    steps, h = 1000, 0.001
    iso, sim = run("isolated", 10.0, 64, [[0, 0, 0]], steps, h, 100)
    per, _ = run("periodic", 20.0, 128, [[0, 0, 0]], steps, h, 100)
    t = np.array([s[0] for s in iso])
    rho_c_iso = np.array([abs(s[1][0][32, 32, 32]) ** 2 for s in iso])
    rho_c_per = np.array([abs(s[1][0][64, 64, 64]) ** 2 for s in per])
    mass = np.array([np.sum(abs(s[1][0]) ** 2) * sim.dV for s in iso])
    en = np.array([energy(sim, s[1][0]) for s in iso])
    phase = np.unwrap(np.angle([np.sum(np.conj(iso[0][1][0]) * s[1][0]) for s in iso]))
    rate = np.polyfit(t, phase, 1)[0]
    d_rho = np.abs(rho_c_iso / rho_c_iso[0] - 1).max()
    d_per = np.abs(rho_c_iso / rho_c_per - 1).max()
    d_m = np.abs(mass / mass[0] - 1).max()
    d_e = np.abs(en / en[0] - 1).max()
    d_om = abs(rate + HT * profile["omega"]) / abs(HT * profile["omega"])
    print(f"soliton in the isolated box: central density drift {d_rho:.2e}, vs periodic (2x box) {d_per:.2e}, mass drift {d_m:.2e}, "
          f"energy drift {d_e:.2e}, phase rate {rate:.4f} vs -hbar_tilde*omega_file {-HT * profile['omega']:.4f} (rel. {d_om:.2e})")
    assert d_m < 1e-6 and d_e < 1e-3 and d_om < 1e-3 and d_rho < 1e-3 and d_per < 5e-3


def pair_acceleration(boundary):
    half, d, steps, h = 18.0, 12.0, 400, 0.001
    out, sim = run(boundary, half, 96, [[-d / 2, 0, 0], [d / 2, 0, 0]], steps, h, 20)
    t = np.array([s[0] for s in out])
    x = cp.asnumpy(sim.grids[0])
    xcm = []
    for _, psis in out:
        rho = abs(psis[0]) ** 2 * (x < 0)            # both solitons are one wave function (the same spin); the left half is soliton 1
        xcm.append(np.sum(x * rho) / np.sum(rho))
    acc = 2 * np.polyfit(t, xcm, 2)[0]               # x_cm = x0 + a t^2 / 2
    return acc, G * profile["mass"] / d ** 2


def main():
    try:
        soliton_stationary()
        for boundary in ("isolated", "periodic"):
            a, a_newton = pair_acceleration(boundary)
            print(f"pair at L/3: {boundary:9s} acceleration of the left soliton {a:+.4f} kpc/Gyr^2, Newton {a_newton:.4f} (ratio {abs(a) / a_newton:.3f})")
            if boundary == "isolated":
                assert a > 0 and abs(a / a_newton - 1) < 0.05, "isolated pair acceleration is not Newtonian"
            else:
                assert abs(abs(a) / a_newton - 1) > 0.10, "periodic reference is expected to deviate by > 10 %"
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()

"""Energy drift of psi + N-body particles in the production solver (energy.csv, E_total = K + W + U_iso logged at every step).
The logged W is computed from the density that the solver itself uses (psi + the smoothed particle density), i.e. the gravitational energy of the
Gaussian-shaped particles of this version: 1/2 int rho' Phi[rho'] with rho' = rho_psi + W rho_particles (psi-particle kernel W, particle-particle W^2).
'no filter' = the same code with the particle filter switched off by monkey-patching (bare CIC density, the previous operator).
Soliton of 5e7 Msun with 2000 particles (1e6 Msun in total, Hernquist, a = 1 kpc) at the soliton, N = 32, box +-5 kpc, T = 0.1 Gyr, windows h.
Reported: max |E - E0| / |W0|, the linear drift of E per Gyr relative to |W0| and the rms oscillation about it, for psi alone, psi + particles
without and with the filter. Usage: python study_particle_energy_psi.py [OUT.csv]"""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import warnings

import cupy as cp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

T_END = 0.1


def run(h, particles, root):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=32, total_time=T_END, h=h, use_sponge=False, output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7,
                                              random_seed=1))
        if particles:
            cp.random.seed(5)
            sim.add_baryons(Baryons(sim, 2000, 1.0e6, init_profile="hernquist", scale_radius=1.0, center=(0.0, 0.0, 0.0), vel_sigma=0.1))
        sim.evolve(save_every=10 ** 6, diagnostics_every=1)
    frame = pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")
    t, E, W = frame["time"].to_numpy(), frame["E_total"].to_numpy(), frame["W"].to_numpy()
    slope, intercept = np.polyfit(t, E - E[0], 1)
    return len(t), np.abs(E - E[0]).max() / abs(W[0]), slope / abs(W[0]), np.std(E - E[0] - slope * t - intercept) / abs(W[0])


def main(out):
    rows = []
    print(f"{'case':22s} {'h':>8s} {'samples':>7s} {'max|dE|/|W0|':>13s} {'drift/Gyr / |W0|':>17s} {'oscillation':>12s}")
    with tempfile.TemporaryDirectory() as root:
        original = Propagator_Class._has_particles, Propagator_Class.smooth_particle_density
        for case in ("psi only", "psi + particles, no filter", "psi + particles, filter"):
            if case.endswith("no filter"):
                Propagator_Class._has_particles = lambda self: False
                Propagator_Class.smooth_particle_density = lambda self, d: sum(list(d)[1:], list(d)[0]) if d else None
            else:
                Propagator_Class._has_particles, Propagator_Class.smooth_particle_density = original
            for h in (2e-3, 1e-3, 5e-4):
                n, dmax, drift, osc = run(h, case != "psi only", root)
                rows.append((case, h, n, dmax, drift, osc))
                print(f"{case:22s} {h:8.0e} {n:7d} {dmax:13.2e} {drift:17.2e} {osc:12.2e}", flush=True)
    if out:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([("case", "h", "samples", "max_dE_over_W0", "drift_per_Gyr_over_W0", "oscillation_over_W0")] + rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

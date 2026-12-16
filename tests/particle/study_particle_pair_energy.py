"""Energy, momentum and angular momentum of a bound pair of N-body particles in the production solver (psi absent, periodic box).

Discrete energy consistent with the smoothing: E = sum(m v^2 / 2) + U, U = integral rho_s1 Phi[rho_s2] dV (interaction energy of the two bodies)
with rho_si = the smoothed density of particle i (Gaussian shape, sigma = 0.85 dx; the pair kernel is W^2) and Phi from the Poisson solver of the
simulation; for 'no filter' rho_si is the bare CIC density (the previous operator, the same code with the filter switched off by monkey-patching).
The self energies 1/2 integral rho_si Phi[rho_si] depend on the position inside a cell, do not enter the force (self-force cancels) and are
reported separately as their variation relative to |U0|. Diagnostics at the synchronous points after every step. Compared: the force frozen over the step (baryon_time_centered_force = False) and the time-centred force (production default).
Reported per run: max |E - E0| / |U0| (absolute error of the discrete energy), the linear drift (least squares, per orbital period) and the rms
oscillation about it, |P| / |m v|, the change of the angular momentum, and the number of orbits.
Usage: python study_particle_pair_energy.py [OUT.csv]"""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class

N, HALF_BOX, MASS, SEPARATION, SPEED, T_END = 64, 2.0, 1.0e9, 0.5, 0.9, 0.05     # SPEED: tangential speed in units of the circular one


def run(h, centred, filtered, root):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-HALF_BOX, HALF_BOX)] * 3, N=N, total_time=1e6 * h, h=h, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, output_root=root)
        sim.baryon_time_centered_force = centred
        pair = Baryons(sim, 2, 2 * MASS, init_profile="uniform")
        sim.add_baryons(pair)
        sim.initialize_simulation()
    G = float(sim.G)
    v = SPEED * np.sqrt(G * 2 * MASS / SEPARATION)
    pair.positions = cp.asarray([[-0.5 * SEPARATION + 0.0003, 0.0121, 0.0], [0.5 * SEPARATION + 0.0003, -0.0079, 0.0]])
    pair.velocities = cp.asarray([[0.0, 0.5 * v, 0.0], [0.0, -0.5 * v, 0.0]])
    pair.invalidate_density_cache()
    ev, prop = sim.evolution, sim.propagator
    ev.num_steps = 10 ** 6
    L = 2 * HALF_BOX

    def single(i):
        full = pair.positions
        pair.positions = full[i:i + 1]
        pair.invalidate_density_cache()
        rho = pair.deposit_to_grid()
        pair.positions = full
        pair.invalidate_density_cache()
        return prop.smooth_particle_density([rho]) if filtered else rho

    def diagnostics():
        rho1, rho2 = single(0), single(1)
        phi1, phi2 = prop.compute_gravity_potential(rho1), prop.compute_gravity_potential(rho2)
        U = float(cp.sum(rho1 * phi2) * sim.dV)
        self_energy = 0.5 * float(cp.sum(rho1 * phi1) * sim.dV) + 0.5 * float(cp.sum(rho2 * phi2) * sim.dV)
        pos, vel = cp.asnumpy(pair.positions), cp.asnumpy(pair.velocities)
        K = 0.5 * MASS * float((vel ** 2).sum())
        r = pos[0] - pos[1]
        r -= L * np.round(r / L)
        return K + U, U, np.linalg.norm(vel.sum(axis=0)) / np.linalg.norm(vel[0]), MASS * (r[0] * (vel[0] - vel[1])[1] - r[1] * (vel[0] - vel[1])[0]) / 2, self_energy

    steps = round(T_END / h)
    series = [diagnostics()]
    with contextlib.redirect_stdout(io.StringIO()):
        for s in range(steps):
            ev._perform_evolution_step([], ev._compute_total_density([]), s + 1, False)
            pair.invalidate_density_cache()
            series.append(diagnostics())
    E, U, P, Lz, S = (np.array(c) for c in zip(*series))
    t = np.arange(steps + 1) * h
    omega = np.sqrt(G * 2 * MASS / SEPARATION ** 3)
    period = 2 * np.pi / omega                                          # of the circular orbit of this separation (a scale, not the exact period)
    slope, intercept = np.polyfit(t, E - E[0], 1)
    oscillation = np.std(E - E[0] - (slope * t + intercept))
    return dict(h=h, steps=steps, orbits=T_END / period, max_dE=np.abs(E - E[0]).max() / abs(U[0]), drift_per_period=slope * period / abs(U[0]),
                oscillation=oscillation / abs(U[0]), P_final=P[-1], P_max=P.max(), dL=np.abs(Lz - Lz[0]).max() / abs(Lz[0]),
                self_variation=(S.max() - S.min()) / abs(U[0]))


def main(out):
    rows = []
    print(f"{'operator':10s} {'force':8s} {'h':>8s} {'steps':>5s} {'orbits':>6s} {'max|dE|/|U|':>12s} {'drift/period':>12s} {'oscill.':>9s} {'|P|/|p1| end':>12s} {'max':>9s} {'max dL/L':>9s} {'self-E var.':>11s}")
    with tempfile.TemporaryDirectory() as root:
        for filtered in (False, True):
            if not filtered:
                original = Propagator_Class._has_particles, Propagator_Class.smooth_particle_density
                Propagator_Class._has_particles = lambda self: False
                Propagator_Class.smooth_particle_density = lambda self, d: sum(list(d)[1:], list(d)[0]) if d else None
            else:
                Propagator_Class._has_particles, Propagator_Class.smooth_particle_density = original
            for centred in (False, True):
                for h in (1e-4, 5e-5, 2.5e-5):
                    r = run(h, centred, filtered, root)
                    rows.append(("filter" if filtered else "no filter", "centred" if centred else "frozen", *r.values()))
                    print(f"{rows[-1][0]:10s} {rows[-1][1]:8s} {h:8.0e} {r['steps']:5d} {r['orbits']:6.1f} {r['max_dE']:12.2e} {r['drift_per_period']:12.2e} "
                          f"{r['oscillation']:9.2e} {r['P_final']:12.2e} {r['P_max']:9.2e} {r['dL']:9.2e} {r['self_variation']:11.2e}", flush=True)
    if out:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([("operator", "force", "h", "steps", "orbits", "max_dE_over_U", "drift_per_period_over_U", "oscillation_over_U",
                                      "P_final", "P_max", "max_dL_over_L", "self_energy_variation_over_U")] + rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

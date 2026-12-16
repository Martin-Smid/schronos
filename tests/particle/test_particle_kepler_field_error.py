"""Test B: error of the FIELD (not of the time integration) felt by a test particle on a circular orbit around a sink.

Setup
    A test particle (negligible mass) orbits a sink at the centre of the periodic box. The numerical orbit (sink field
    computed on the grid by the k-space Poisson solver, interpolated to the particle by CIC, particle moved by
    NBody.drift) is compared with the analytic orbit in the INDEPENDENT analytic force (same formula as in
    tests/sink/test_sink_binary_kepler.py): force of a Gaussian source of width eps on a point receiver plus the
    mean-density term -(4 pi / 3) G M r / V of the periodic Poisson solver. In this force the circular orbit is exact:
    radius r0, speed v = sqrt(r0 a(r0)), constant angular momentum and angular velocity v / r0.
    The time error (covered by test_particle_kepler_orbit.py) is made negligible by a small step; it is checked below.

Scanned: grid N, softening eps / dx, radius r / L (the analytic formula is expected to hold only for r <~ L/4, where the
    periodic images (cubic anisotropy, O(r^3 / L^5)) are still small).

Measured
    1) acceleration error |a_grid - a_analytic| / |a_analytic| vs r / L (3 directions: axis, xy diagonal, xyz diagonal),
    2) over N_ORBITS orbits: maximal drift of the orbital radius, error of the mean angular velocity (period),
       maximal change of the angular momentum.
Run from the repository root:  python tests/particle/test_particle_kepler_field_error.py
Output: tests/particle/results/kepler_field_error_acc.csv, kepler_field_error_orbit.csv, kepler_field_error.png (git-ignored)."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erf

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

OUT = ROOT / "tests/particle/results"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------------------
# TEST PARAMETERS (units: kpc, Msun, Gyr)
# ---------------------------------------------------------------------------------------------------------
BOX = 10.0                          # the box is [-BOX, BOX]^3 [kpc], L = 20 kpc
M_SINK = 5.0e10                     # mass of the central sink [Msun]
M_PARTICLE = 1.0                    # mass of the test particle [Msun] (negligible)
GRIDS = [32, 64, 128]               # grid resolutions (dx = 0.625, 0.3125, 0.156 kpc)
EPS_OVER_DX = [0.5, 1.0, 2.0]       # sink softening (Gaussian width) in cells
ACC_R_OVER_L = [0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]    # radii of the acceleration scan
ORBIT_R_OVER_L = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]                         # radii of the orbits
N_ORBITS = 3                        # integrated orbits
STEPS_PER_ORBIT = 160               # window length h = period / STEPS_PER_ORBIT (drift adds substeps by its own criterion)
DIRECTIONS = [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]              # directions of the acceleration scan

# Region where the analytic force must describe the box: r <= L/4, source resolved (eps >= 2 dx; eps = dx leaves a grid-scale
# checkerboard of the sampled source and eps = dx/2 is garbage, both are only shown) and the receiver far enough from the
# source for CIC to resolve the force (r >= 4 dx and r >= 2 eps).
REGION_R_OVER_L_MAX = 0.25
REGION_MIN_EPS_OVER_DX = 2.0
# Measured in the region (A100, N = 32..128, eps = 2 dx): thresholds have ~3x margin.
MAX_ACC_ERROR_REGION = 4.0e-2       # measured max 1.3e-2 (at r = L/4 for every N: periodic-image anisotropy, N independent)
MAX_RADIUS_DRIFT_REGION = 2.5e-2    # measured max 8.3e-3 (N = 32, r = L/4)
MAX_OMEGA_ERROR_REGION = 2.5e-2     # measured max 8.6e-3 (N = 32, r = 0.15 L)
MAX_ANGULAR_MOMENTUM_REGION = 1.3e-2   # measured max 4.2e-3 (r = L/4, N independent: the periodic field is not exactly central)
CONVERGENCE_FACTOR = 2.0            # measured: mean acceleration error at r = 0.16, 0.20 L is 7.2e-3, 3.2e-3, 2.2e-3 for N = 32, 64, 128
MIN_BREAKDOWN_FACTOR = 3.0          # measured: error at r = 0.4 L / error at r = L/4 is 15 (N = 128, eps = 2 dx)
MAX_TIME_ERROR_FRACTION = 0.2       # change of the radius drift when h is halved, relative to the drift


def analytic_acceleration(G, eps, volume, r):
    """Inward acceleration at distance r (analytic, independent of the code): Gaussian source + periodic mean-density term."""
    x = r / eps
    enclosed = erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * np.exp(-0.5 * x * x)
    return G * M_SINK * enclosed / r ** 2 - 4.0 * np.pi / 3.0 * G * M_SINK * r / volume


def build_system(n_grid, eps):
    """Sink with Gaussian source of width eps at the box centre + force grids of its field. Returns (sim, forces)."""
    sim = Simulation_Class(
        dim=3,                              # 3D simulation
        boundaries=[(-BOX, BOX)] * 3,       # box, the centre is at (0, 0, 0)
        N=n_grid,                           # grid resolution
        total_time=0.01,                    # not used, evolve() is not called
        h=0.0006,                           # not used
        order_of_evolution=2,
        use_gravity=True,
        use_units=True,                     # kpc, Msun, Gyr
        use_sponge=False,
        self_int=False,
    )
    sink = SinkNBody(
        simulation=sim,
        N_sinks=1,
        initial_masses=[M_SINK],
        initial_positions=[[0.0, 0.0, 0.0]],
        initial_velocities=[[0.0, 0.0, 0.0]],
        softening_bh=eps,                   # Gaussian width of the source
        smooth_force=False,                 # point receiver: the analytic force below is for a point receiver
    )
    sim.add_baryons(sink)
    sim.initialize_simulation()
    phi_sink = sim.evolution._compute_sink_potential_analytic_kspace()
    return sim, sim.propagator.compute_force_grids_from_potential(phi_sink)


def build_particle(sim, position, velocity):
    """One test particle at the given position with the given velocity."""
    particle = Baryons(simulation=sim, N_particles=1, total_mass=M_PARTICLE, init_profile="uniform")
    particle.positions = cp.asarray([position], dtype=cp.float64)
    particle.velocities = cp.asarray([velocity], dtype=cp.float64)
    particle.invalidate_density_cache()
    return particle


def grid_acceleration(particle, forces, position):
    """Acceleration at `position` by the same CIC interpolation that NBody.drift uses."""
    particle.positions = cp.asarray([position], dtype=cp.float64)
    return cp.asnumpy(particle._interpolate_force_trilinear(*forces))[0]


def acceleration_error(particle, forces, G, eps, volume, r):
    """Worst over DIRECTIONS: vector, radial and tangential error of the grid acceleration relative to the analytic one."""
    a_an = analytic_acceleration(G, eps, volume, r)
    vec, rad, tan = 0.0, 0.0, 0.0
    for d in DIRECTIONS:
        n = np.array(d) / np.linalg.norm(d)
        a = grid_acceleration(particle, forces, list(r * n))
        a_r = a @ n                                         # radial component (negative = towards the sink)
        vec = max(vec, np.linalg.norm(a + a_an * n) / a_an)
        rad = max(rad, abs(-a_r / a_an - 1.0))
        tan = max(tan, np.linalg.norm(a - a_r * n) / a_an)
    return vec, rad, tan


def run_orbit(sim, forces, r0, v0, h, n_steps):
    """Orbit from NBody.drift in the grid field. Returns (radius, angle, angular momentum per unit mass) at every window."""
    particle = build_particle(sim, [r0, 0.0, 0.0], [0.0, v0, 0.0])
    radius, angle, ang_mom = [], [], []
    for step in range(n_steps + 1):
        x = cp.asnumpy(particle.positions)[0]
        v = cp.asnumpy(particle.velocities)[0]
        radius.append(np.linalg.norm(x))
        angle.append(np.arctan2(x[1], x[0]))
        ang_mom.append(np.linalg.norm(np.cross(x, v)))
        if step < n_steps:
            particle.drift(dt=h, potential_grid=forces, first_step=(step == 0), last_step=(step == n_steps - 1))
    return np.array(radius), np.unwrap(angle), np.array(ang_mom)


def orbit_errors(radius, angle, ang_mom, r0, omega, total_time):
    """Maximal radius drift, error of the mean angular velocity and maximal change of the angular momentum."""
    drift = np.abs(radius / r0 - 1.0).max()
    omega_err = abs((angle[-1] - angle[0]) / total_time / omega - 1.0)
    return drift, omega_err, np.abs(ang_mom / ang_mom[0] - 1.0).max()


def main():
    acc_rows, orbit_rows = [], []
    for n_grid in GRIDS:
        for eps_dx in EPS_OVER_DX:
            dx = 2.0 * BOX / n_grid
            eps = eps_dx * dx
            sim, forces = build_system(n_grid, eps)
            G, volume = float(sim.G), (2.0 * BOX) ** 3
            probe = build_particle(sim, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            print(f"\nN = {n_grid}, eps = {eps_dx} dx = {eps:.4f} kpc (dx = {dx:.4f})")

            for r_l in ACC_R_OVER_L:
                vec, rad, tan = acceleration_error(probe, forces, G, eps, volume, r_l * 2.0 * BOX)
                acc_rows.append(dict(N=n_grid, eps_over_dx=eps_dx, r_over_L=r_l, r=r_l * 2.0 * BOX,
                                     err_vector=vec, err_radial=rad, err_tangential=tan))
            for r_l in ORBIT_R_OVER_L:
                r0 = r_l * 2.0 * BOX
                a = analytic_acceleration(G, eps, volume, r0)
                v0 = np.sqrt(r0 * a)                        # circular velocity in the analytic force
                omega = v0 / r0
                h = 2.0 * np.pi / omega / STEPS_PER_ORBIT
                n_steps = N_ORBITS * STEPS_PER_ORBIT
                errors = orbit_errors(*run_orbit(sim, forces, r0, v0, h, n_steps), r0, omega, n_steps * h)
                row = dict(N=n_grid, eps_over_dx=eps_dx, r_over_L=r_l, r=r0, radius_drift=errors[0],
                           omega_error=errors[1], ang_mom_change=errors[2])
                if n_grid == GRIDS[-1] and eps_dx == 1.0 and r_l == 0.20:
                    # time error check: halve h, the field error must dominate
                    errors2 = orbit_errors(*run_orbit(sim, forces, r0, v0, h / 2, 2 * n_steps), r0, omega, n_steps * h)
                    row["time_check_drift_h/2"] = errors2[0]
                orbit_rows.append(row)
                print(f"  r/L = {r_l:.2f}: radius drift {errors[0]:.2e}, omega error {errors[1]:.2e}, "
                      f"L change {errors[2]:.2e}")
            # acceleration error table of this case
            for row in acc_rows[-len(ACC_R_OVER_L):]:
                print(f"  acc r/L = {row['r_over_L']:.2f}: vector {row['err_vector']:.2e} radial {row['err_radial']:.2e} "
                      f"tangential {row['err_tangential']:.2e}")
            del sim, forces, probe
            cp.get_default_memory_pool().free_all_blocks()

    acc = pd.DataFrame(acc_rows)
    orb = pd.DataFrame(orbit_rows)
    acc.to_csv(OUT / "kepler_field_error_acc.csv", index=False)
    orb.to_csv(OUT / "kepler_field_error_orbit.csv", index=False)

    # --- plot
    colors = {32: "tab:red", 64: "tab:orange", 128: "tab:blue"}
    styles = {0.5: ":", 1.0: "-", 2.0: "--"}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    panels = [(acc, "err_vector", "acceleration error |da| / |a|", ax[0, 0]),
              (orb, "radius_drift", "max |r / r0 - 1| over 3 orbits", ax[0, 1]),
              (orb, "omega_error", "|omega / omega_analytic - 1|", ax[1, 0]),
              (orb, "ang_mom_change", "max |L / L0 - 1|", ax[1, 1])]
    for df, column, label, a in panels:
        for n_grid in GRIDS:
            for eps_dx in EPS_OVER_DX:
                s = df[(df.N == n_grid) & (df.eps_over_dx == eps_dx)]
                a.plot(s.r_over_L, s[column].clip(lower=1e-10), styles[eps_dx], color=colors[n_grid], marker="o", ms=3,
                       label=f"N={n_grid}, eps={eps_dx} dx")
        a.axvline(REGION_R_OVER_L_MAX, color="k", lw=1)
        a.set(yscale="log", xlabel="r / L", ylabel=label, title=label)
        a.grid(True, which="both", alpha=0.3)
    ax[0, 0].legend(fontsize=7, ncol=3)
    fig.suptitle("Field error of a test particle orbiting a sink in the periodic box (black line: r = L/4)")
    fig.tight_layout()
    fig.savefig(OUT / "kepler_field_error.png", dpi=150)

    # --- region where the analytic force must hold: r <= L/4, eps >= 2 dx, r >= 4 dx and r >= 2 eps
    def in_region(df):
        dx = 2.0 * BOX / df.N
        return (df.r_over_L <= REGION_R_OVER_L_MAX + 1e-9) & (df.eps_over_dx >= REGION_MIN_EPS_OVER_DX) & (df.r >= 4.0 * dx) & \
               (df.r >= 2.0 * df.eps_over_dx * dx)

    acc_reg, orb_reg = acc[in_region(acc)], orb[in_region(orb)]
    max_acc = acc_reg.err_vector.max()
    max_drift, max_omega, max_L = orb_reg.radius_drift.max(), orb_reg.omega_error.max(), orb_reg.ang_mom_change.max()
    print(f"\nregion r <= L/4, eps >= 2 dx, r >= 4 dx, r >= 2 eps: max acceleration error {max_acc:.2e}, "
          f"radius drift {max_drift:.2e}, omega error {max_omega:.2e}, angular momentum change {max_L:.2e}")
    def acc_error(n, r_l, eps_dx=REGION_MIN_EPS_OVER_DX):
        return acc[(acc.N == n) & (acc.r_over_L == r_l) & (acc.eps_over_dx == eps_dx)].err_vector.iloc[0]

    print("acceleration error vs r / L (N = %d, eps = 2 dx): %s" % (GRIDS[-1], ", ".join(
        f"{r:.2f}: {acc_error(GRIDS[-1], r):.1e}" for r in ACC_R_OVER_L)))
    breakdown = acc_error(GRIDS[-1], 0.40) / acc_error(GRIDS[-1], REGION_R_OVER_L_MAX)
    print(f"breakdown: error at r = 0.4 L is {breakdown:.1f}x the error at L/4")

    # --- convergence with N at eps = 2 dx (radii inside the region for every N, away from the L/4 image floor)
    mean_err = [np.mean([acc_error(n, 0.16), acc_error(n, 0.20)]) for n in GRIDS]
    print(f"mean acceleration error (r/L = 0.16, 0.20, eps = 2 dx) for N = {GRIDS}: " + ", ".join(f"{e:.2e}" for e in mean_err))
    conv_ok = all(b < a for a, b in zip(mean_err[:-1], mean_err[1:])) and mean_err[-1] < mean_err[0] / CONVERGENCE_FACTOR

    # --- time error is negligible: halving h changes the radius drift by a small fraction
    check = orb.dropna(subset=["time_check_drift_h/2"]).iloc[0]
    time_change = abs(check["time_check_drift_h/2"] - check.radius_drift) / check.radius_drift
    print(f"time-step check (N = {GRIDS[-1]}, eps = dx, r/L = 0.2): radius drift {check.radius_drift:.3e} with h, "
          f"{check['time_check_drift_h/2']:.3e} with h/2 (relative change {time_change:.2f})")

    assert time_change < MAX_TIME_ERROR_FRACTION, f"time error is not negligible (change {time_change:.2f})"
    assert conv_ok, f"the acceleration error does not decrease with N (by >= {CONVERGENCE_FACTOR}x from N = {GRIDS[0]} to {GRIDS[-1]})"
    assert breakdown > MIN_BREAKDOWN_FACTOR, f"no degradation of the force beyond L/4 (factor {breakdown:.1f})"
    assert max_acc < MAX_ACC_ERROR_REGION, f"acceleration error {max_acc:.2e} in the region"
    assert max_drift < MAX_RADIUS_DRIFT_REGION, f"radius drift {max_drift:.2e} in the region"
    assert max_omega < MAX_OMEGA_ERROR_REGION, f"angular velocity error {max_omega:.2e} in the region"
    assert max_L < MAX_ANGULAR_MOMENTUM_REGION, f"angular momentum change {max_L:.2e} in the region"
    print(f"PASS: in r <= L/4 acceleration error {max_acc:.1e}, radius drift {max_drift:.1e}, "
          f"omega error {max_omega:.1e}, angular momentum change {max_L:.1e}; error decreases with N")


if __name__ == "__main__":
    main()

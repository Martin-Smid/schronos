"""Check: the particle-mesh part (NBody / Baryons) works for dim = 1, 2 and 3. Only dim = 3 is validated against physics
(tests/particle/*, the bitwise reference sets); dim = 1, 2 are supported and covered by these smoke tests.

For d = 1, 2, 3 (grid N^d, anisotropic box):
    1) CIC deposit conserves the mass and the first moment (particles away from the box edge, no wrap),
    2) CIC interpolation reproduces a linear force field exactly,
    3) deposit and interpolation are adjoint: sum(rho F) dV = m sum_p F(x_p) (random positions, wrap, periodic F),
    4) periodic wrap in every dimension: a particle shifted by +-L along one axis gives the same deposit and force,
    5) free drift (zero force) moves a particle by v dt with the periodic wrap; the potential path (FFT force) gives
       the exact derivative of a cosine potential at the grid nodes,
    6) leapfrog (NBody.drift) in a harmonic force field follows the analytic oscillation (DKD, error ~ (omega dt)^2),
    7) Baryons initial conditions have the right shapes (every profile, ValueError where a profile needs more dimensions),
    8) dim = 2: a particle coupled to a wave function through Evolution (Poisson solve, force grids, drift) runs and
       conserves the particle mass on the grid.
Sinks, rotation curves and ring planes other than 'xy' stay 3D only."""

from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

N_GRID = 16
BOXES = [(-1.0, 2.0), (0.5, 1.5), (-3.0, -1.0)]        # anisotropic box, the first d axes are used


def stub_sim(d):
    boundaries = BOXES[:d]
    dx = [(hi - lo) / N_GRID for lo, hi in boundaries]
    return SimpleNamespace(dim=d, N=N_GRID, boundaries=boundaries, dx=dx, dV=float(np.prod(dx)))


def nodes(sim):
    """Coordinates of the grid nodes (node i of axis j sits at low_j + i dx_j, the convention of the CIC kernels)."""
    axes = [lo + np.arange(N_GRID) * h for (lo, _), h in zip(sim.boundaries, sim.dx)]
    return np.meshgrid(*axes, indexing="ij")


def interior_positions(sim, rng, n):
    """Random positions at least one cell away from the upper edge (the linear field needs the upper neighbour node)."""
    return np.stack([rng.uniform(lo, hi - 1.0001 * h, n) for (lo, hi), h in zip(sim.boundaries, sim.dx)], axis=1)


def particles(sim, pos, mass=1.7):
    body = NBody(sim, pos.shape[0], mass * pos.shape[0])
    body.positions = cp.asarray(pos, dtype=cp.float64)
    body.invalidate_density_cache()
    return body


def check_deposit_and_interpolation(d, rng):
    sim = stub_sim(d)
    X = nodes(sim)
    pos = interior_positions(sim, rng, 50)
    body = particles(sim, pos)
    rho = body.deposit_to_grid()
    assert rho.shape == (N_GRID,) * d
    mass = float(rho.sum()) * sim.dV
    assert abs(mass / (body.m_particle * 50) - 1.0) < 1e-13, f"d={d}: mass {mass}"
    for j in range(d):                                              # first moment: CIC is exact for it
        moment = float(cp.sum(rho * cp.asarray(X[j]))) * sim.dV
        assert abs(moment - body.m_particle * pos[:, j].sum()) < 1e-11 * abs(body.m_particle * pos[:, j].sum()), (d, j)
    # a linear force field is reproduced exactly (F_c = a_c + sum_j b_cj x_j)
    a, b = rng.normal(size=d), rng.normal(size=(d, d))
    grids = [cp.asarray(a[c] + sum(b[c, j] * X[j] for j in range(d))) for c in range(d)]
    forces = cp.asnumpy(body._interpolate_force_trilinear(*grids))
    exact = a[None, :] + pos @ b.T
    assert forces.shape == (50, d)
    assert np.abs(forces - exact).max() < 1e-12 * max(1.0, np.abs(exact).max()), f"d={d}: linear field error"
    # adjoint property with wrapped positions and a random periodic field
    pos = rng.uniform(-7.0, 7.0, (200, d))
    body = particles(sim, pos)
    rho = body.deposit_to_grid()
    F = [cp.asarray(rng.normal(size=(N_GRID,) * d)) for _ in range(d)]
    forces = body._interpolate_force_trilinear(*F)
    for c in range(d):
        lhs = float(cp.sum(rho * F[c])) * sim.dV
        rhs = body.m_particle * float(forces[:, c].sum())
        assert abs(lhs - rhs) < 1e-11 * max(1.0, abs(lhs)), f"d={d} comp {c}: adjoint {lhs} vs {rhs}"
    # periodic wrap in every dimension
    pos = rng.uniform(-1.0, 1.5, (20, d)) * 0.5 + np.array([lo for lo, _ in sim.boundaries])[None, :] + 0.5
    ref = particles(sim, pos)
    rho_ref, f_ref = ref.deposit_to_grid(), ref._interpolate_force_trilinear(*F)
    for j in range(d):
        for sign in (-2, 1, 3):
            shifted = pos.copy()
            shifted[:, j] += sign * (sim.boundaries[j][1] - sim.boundaries[j][0])
            other = particles(sim, shifted)
            assert float(cp.abs(other.deposit_to_grid() - rho_ref).max()) < 1e-11 * float(rho_ref.max()), (d, j, sign)
            assert float(cp.abs(other._interpolate_force_trilinear(*F) - f_ref).max()) < 1e-10, (d, j, sign)
    print(f"  d={d}: deposit (mass, first moment), linear field, adjoint, periodic wrap: OK")


def check_free_drift_and_potential(d, rng):
    sim = stub_sim(d)
    zero = [cp.zeros((N_GRID,) * d)] * d
    pos = interior_positions(sim, rng, 5)
    vel = rng.normal(size=(5, d))
    lo = np.array([b[0] for b in sim.boundaries]); L = np.array([b[1] - b[0] for b in sim.boundaries])
    for grids in (zero, zero + [cp.zeros((N_GRID,) * d)] * (3 - d)):          # dim grids, or padded to 3 like the propagator
        body = particles(sim, pos)
        body.velocities = cp.asarray(vel)
        t = 0.0
        for dt in (0.1, 0.2, -0.05, 0.15):                                  # positions wrap around the box
            body.drift(dt, grids)
            t += dt
        expected = lo + np.mod(pos + vel * t - lo, L)
        err = np.abs(cp.asnumpy(body.positions) - expected)
        assert np.minimum(err, L - err).max() < 1e-13, f"d={d}: free drift {err.max()}"
        assert np.abs(cp.asnumpy(body.velocities) - vel).max() == 0.0
    # potential path: Phi = sum_j cos(2 pi m_j (x_j - lo_j) / L_j); force = -grad Phi, exact at the nodes
    X = nodes(sim)
    m = [1, 2, 1][:d]
    phi = sum(cp.asarray(np.cos(2 * np.pi * m[j] * (X[j] - lo[j]) / L[j])) for j in range(d))
    idx = rng.integers(0, N_GRID, (6, d))
    pos = np.stack([lo[j] + idx[:, j] * sim.dx[j] for j in range(d)], axis=1)
    body = particles(sim, pos)
    forces = cp.asnumpy(body.interpolate_force_from_grid(phi))
    exact = np.stack([2 * np.pi * m[j] / L[j] * np.sin(2 * np.pi * m[j] * (pos[:, j] - lo[j]) / L[j]) for j in range(d)], axis=1)
    assert np.abs(forces - exact).max() < 1e-10, f"d={d}: force from the potential"
    print(f"  d={d}: free drift with wrap (dim and padded force grids), force from a potential: OK")


def check_harmonic_oscillation(d):
    sim = stub_sim(d)
    X = nodes(sim)
    centre = np.array([0.5 * (lo + hi) for lo, hi in sim.boundaries])
    omega = 2 * np.pi * np.array([1.0, 1.5, 2.0])[:d]
    amp = 0.05
    grids = [cp.asarray(-omega[j] ** 2 * (X[j] - centre[j])) for j in range(d)]       # linear field: interpolated exactly
    body = particles(sim, centre[None, :] + amp)
    body.velocities = cp.zeros((1, d))
    dt, steps = 0.004, 250                                                            # one period of the slowest axis
    err = 0.0
    for n in range(1, steps + 1):
        body.drift(dt, grids)
        t = n * dt
        exact = centre + amp * np.cos(omega * t)
        err = max(err, float(np.abs(cp.asnumpy(body.positions)[0] - exact).max()) / amp)
    assert err < 1e-2, f"d={d}: harmonic oscillation error {err:.2e} of the amplitude"
    print(f"  d={d}: leapfrog in a harmonic field follows the analytic orbit over {steps} windows (max error {err:.1e} A)")


def check_initial_conditions():
    for d in (1, 2, 3):
        sim = stub_sim(d)
        sim.grids = nodes(sim)
        for profile, kwargs in (("hernquist", {}), ("uniform", {}), ("cold_clump", {}), ("spherical_clump", {"radius": 0.1}),
                                ("ring", {"radius": 0.1}), ("disk", {"radius": 0.1})):
            if (profile == "ring" and d == 1) or (profile == "disk" and d == 1):
                try:
                    Baryons(sim, 8, 1.0, init_profile=profile, **kwargs)
                except ValueError:
                    continue
                raise AssertionError(f"d=1 {profile} must raise ValueError")
            with redirect_stdout(io.StringIO()):
                b = Baryons(sim, 8, 1.0, init_profile=profile, vel_sigma=0.1, **kwargs)
            assert b.positions.shape == (8, d) and b.velocities.shape == (8, d), (d, profile)
            assert bool(cp.all(cp.isfinite(b.positions))) and bool(cp.all(cp.isfinite(b.velocities))), (d, profile)
            b.positions = b.positions                                      # wrap check below through the deposit
            assert abs(float(b.deposit_to_grid().sum()) * sim.dV - 1.0) < 1e-12, (d, profile)
    try:
        Baryons(stub_sim(2), 4, 1.0, init_profile="ring", plane="xz", radius=0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("a ring in the xz plane needs dim = 3")
    print("  Baryons initial conditions for d = 1, 2, 3 (shapes, finite, mass on the grid; unsupported combinations raise)")


def check_wave_coupling_2d():
    tmp = tempfile.mkdtemp(prefix="dim_agnostic_")
    try:
        with redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=2, boundaries=[(-5.0, 5.0)] * 2, N=32, total_time=0.02, h=0.002, use_gravity=True,
                                   use_units=False, use_sponge=False, self_int=False, save_max_vals=False, m_s=2.5e-22,
                                   output_root=tmp)
            wave = Wave_vector_class(packet_type="gaussian", means=[0, 0], st_deviations=[0.8, 0.8], simulation=sim, mass=1,
                                     omega=1, momenta=[0, 0], spin=0)
            sim.add_wave_vector(wave)
            star = Baryons(sim, 8, 0.1, init_profile="cold_clump", center=(1.0, 0.5), velocity=(0.0, 0.2), pos_sigma=0.1)
            sim.add_baryons(star)
            sim.initialize_simulation()
            before = cp.asnumpy(star.positions).copy()
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
        after = cp.asnumpy(star.positions)
        assert after.shape == (8, 2) and np.all(np.isfinite(after)) and np.all(np.isfinite(cp.asnumpy(star.velocities)))
        assert np.abs(after - before).max() > 0.0, "the particles did not move"
        mass = float(star.deposit_to_grid().sum()) * float(sim.dV)
        assert abs(mass / 0.1 - 1.0) < 1e-12, mass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  d=2: particles + wave function through Evolution (Poisson, force grids, drift): runs, particle mass conserved")


def main():
    rng = np.random.default_rng(11)
    for d in (1, 2, 3):
        check_deposit_and_interpolation(d, rng)
        check_free_drift_and_potential(d, rng)
        check_harmonic_oscillation(d)
    check_initial_conditions()
    check_wave_coupling_2d()
    print("PASS: particle-mesh mechanics for dim = 1, 2, 3")


if __name__ == "__main__":
    main()

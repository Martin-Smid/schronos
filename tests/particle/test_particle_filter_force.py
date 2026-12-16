"""Check: gravity between N-body particles on the periodic mesh (CIC + Gaussian shape of 0.85 dx + spectral gradient). Regression of the force artifact.

Before the Gaussian shape, the spectral gradient of the potential of a bare CIC point source rang at the grid scale with an absolute amplitude that did not decay with
distance: an axial pair of unit masses at 12 dx attracted with the wrong sign (a_x = -0.053 instead of +0.0069 for G = M = 1, N = 64), and the radial force alternated
in sign between neighbouring separations. Everything is evaluated through the gravity path of Evolution (_compute_total_density -> potential -> force grids ->
for_particles), N = 64, dx = 1, G = 1, particles of mass 1; the reference of the point-mass force is the Ewald sum of the periodic lattice.
    1) the filter has W(0) = 1 and conserves the mass of the particle density; without particles no filter is built or applied; isolated gravity is not filtered,
    2) axial pairs exactly on nodes, r = 8 ... 16 (even and odd): a_x / Ewald within 1 %, never attractive-to-repulsive; the unfiltered path fails (wrong sign),
    3) axial pairs at subcell offsets: within 3 %,
    4) isotropic random pairs at 4, 6, 8, 12 dx: radial ratio within 7 %, transverse < 0.1 of Newton, no wrong sign,
    5) self-force of one particle and pair symmetry |a1 + a2|: round-off,
    6) a particle at 6, 8, 12 dx from a smooth Gaussian density (sigma 3 dx): force vs the analytic Gaussian force (periodic images by Ewald),
    7) discrete action-reaction between the particle and that smooth density (the field receives with the unfiltered spectral gradient): round-off."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np
from scipy.special import erf, erfc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Propagator_Class import ForceGrids, PARTICLE_FILTER_SIGMA

N = 64
L = float(N)


def ewald(d, alpha=5.6 / N):
    """Periodic acceleration (G = M = 1, toward the source) at displacement d from the source, per unit mass."""
    img = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], float) * L
    kv = np.array([(i, j, k) for i in range(-8, 9) for j in range(-8, 9) for k in range(-8, 9) if (i, j, k) != (0, 0, 0)], float) * 2 * np.pi / L
    r = d[None] + img
    rr = np.linalg.norm(r, axis=1)
    f = (erfc(alpha * rr) + 2 * alpha * rr / np.sqrt(np.pi) * np.exp(-(alpha * rr) ** 2)) / rr ** 3
    kw = np.exp(-(kv ** 2).sum(1) / (4 * alpha ** 2)) / (kv ** 2).sum(1)
    return (f[:, None] * r).sum(0) + 4 * np.pi / L ** 3 * ((kw * np.sin(kv @ d)) @ kv)


def gaussian_factor(r, s):
    return erf(r / (np.sqrt(2) * s)) - np.sqrt(2 / np.pi) * (r / s) * np.exp(-r ** 2 / (2 * s ** 2))


def build(root, n_particles=2, boundary="periodic", particles=True):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-L / 2, L / 2)] * 3,
            N=N,
            total_time=0.01,
            h=0.01,
            use_gravity=True,
            use_units=False,
            use_sponge=False,
            output_root=root,
        )
        sim.poisson_boundary = boundary
        bodies = None
        if particles:
            bodies = Baryons(
                simulation=sim,
                N_particles=n_particles,
                total_mass=float(n_particles),
                init_profile="uniform",
            )
            sim.add_baryons(bodies)
        sim.initialize_simulation()
    return sim, bodies


def node_to_position(x):
    return np.asarray(x, dtype=float) - L / 2


def accelerations(sim, bodies, nodes, extra_density=None, filtered=True):
    """Accelerations of the particles at the given node-unit coordinates, through the gravity path of Evolution."""
    prop = sim.propagator
    bodies.positions = cp.asarray(node_to_position(nodes))
    bodies.invalidate_density_cache()
    if filtered:
        density = sim.evolution._compute_total_density([])
    else:
        density = bodies.deposit_to_grid()                    # the original path: bare CIC density, unfiltered grids
    if extra_density is not None:
        density = density + cp.asarray(extra_density)
    forces = prop.compute_force_grids_from_potential(prop.compute_gravity_potential(density))
    return cp.asnumpy(bodies._interpolate_force_trilinear(*(forces.for_particles() if filtered else forces)))


def main():
    rng = np.random.default_rng(5)
    with TemporaryDirectory() as root:
        sim, bodies = build(root)
        prop = sim.propagator

        # 1) normalisation, mass, no work without particles, isolated gravity untouched
        W = prop._particle_filter()
        assert float(W[0, 0, 0]) == 1.0
        assert abs(float(W[0, 0, 1]) - np.exp(-0.5 * PARTICLE_FILTER_SIGMA ** 2 * (2 * np.pi / L) ** 2)) < 1e-15
        raw = cp.asarray(rng.random((N, N, N)))
        assert abs(float(prop.smooth_particle_density([raw]).sum() / raw.sum()) - 1) < 1e-13
        assert isinstance(prop.compute_force_grids_from_potential(cp.zeros((N, N, N))), ForceGrids)
        sim_no, _ = build(root, particles=False)
        sim_no.propagator.smooth_particle_density = None             # must never be called, and no filter may be built
        sim_no.evolution._compute_total_density([])
        sim_no.propagator.compute_force_grids_from_potential(cp.zeros((N, N, N))).for_particles()
        assert sim_no.propagator._particle_filter_k is None
        sim_iso, _ = build(root, boundary="isolated")
        marker = cp.ones((N, N, N))
        assert sim_iso.propagator.smooth_particle_density([marker]) is marker, "isolated gravity must keep the CIC particles"

        # 2) axial pairs on nodes, r = 8 ... 16: wrong sign before, within 1 % now
        wrong_old = 0
        for r in range(8, 17):
            nodes = [[20.0, 32.0, 32.0], [20.0 + r, 32.0, 32.0]]
            a = accelerations(sim, bodies, nodes)[0, 0]
            ref = ewald(np.array([float(r), 0, 0]))[0]
            assert 0.99 < a / ref < 1.01, f"axial node pair r = {r}: a_x / Ewald = {a / ref:.4f}"
            wrong_old += accelerations(sim, bodies, nodes, filtered=False)[0, 0] < 0
        assert wrong_old >= 3, "the unfiltered path must show the original wrong-sign force on axial pairs (the test would not detect the defect)"

        # 3) subcell offsets of axial pairs
        for r in (9, 12, 15):
            for off in [(0.5, 0, 0), (0, 0.5, 0.5), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.37, 0.11, 0.83)]:
                p1 = np.array([20.0, 32.0, 32.0]) + off
                p2 = p1 + np.array([r, 0, 0])
                a = accelerations(sim, bodies, [p1, p2])[0, 0]
                ref = ewald(np.array([float(r), 0, 0]))[0]
                assert 0.97 < a / ref < 1.03, f"axial pair r = {r}, offset {off}: {a / ref:.4f}"

        # 4) isotropic random pairs
        for r in (4, 6, 8, 12):
            for _ in range(12):
                u = rng.normal(size=3)
                u /= np.linalg.norm(u)
                p1 = rng.uniform(20, 44, 3)
                a = accelerations(sim, bodies, [p1, p1 + r * u])[0]
                ref = ewald(r * u)
                radial = a @ u / (ref @ u)
                assert 0.93 < radial < 1.07, f"random pair r = {r}: radial ratio {radial:.3f}"
                assert np.linalg.norm(a - (a @ u) * u) < 0.1 / r ** 2, "transverse force"

        # 5) self-force and pair symmetry
        for _ in range(10):
            single = accelerations(sim, bodies, [rng.uniform(0, L, 3), rng.uniform(0, L, 3)])  # two far-ish bodies; use a coincident-free check below
        p = rng.uniform(10, 50, 3)
        a = accelerations(sim, bodies, [p, p + np.array([0.0, 0.0, 0.0])])   # coincident pair: forces cancel exactly (self + mutual of one point)
        assert np.abs(a).max() < 1e-12
        for r in (4, 9):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            p1 = rng.uniform(20, 44, 3)
            a = accelerations(sim, bodies, [p1, p1 + r * u])
            assert np.abs(a.sum(axis=0)).max() < 1e-12 * np.linalg.norm(a[0]), "pair forces must be equal and opposite"
        sim1, one = build(root, n_particles=1)
        for _ in range(10):
            assert np.abs(accelerations(sim1, one, [rng.uniform(0, L, 3)])).max() < 1e-12, "self-force"

        # 6) and 7) particle and a smooth Gaussian density
        sigma_blob = 3.0
        x = np.arange(N)
        for sep in (6, 8, 12):
            center = np.array([32.3, 31.8, 32.6])
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            g = [np.exp(-0.5 * ((((x - center[a] + L / 2) % L) - L / 2) / sigma_blob) ** 2) for a in range(3)]
            blob = g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
            blob /= blob.sum()                                       # mass 1, dV = 1
            particle = center - sep * u
            a = accelerations(sim1, one, [particle], extra_density=blob)[0]
            ref = ewald(sep * u) * gaussian_factor(sep, sigma_blob)
            ratio = a @ u / (ref @ u)
            tolerance = {6: 0.07, 8: 0.05, 12: 0.03}[sep]
            assert abs(ratio - 1) < tolerance, f"particle at {sep} dx from a Gaussian: {ratio:.3f}"
            # force on the Gaussian from the particle: the field receives with the exact spectral gradient and no filter
            density_particle = sim1.evolution._compute_total_density([])
            field = sim1.propagator.compute_force_grids_from_potential(sim1.propagator.compute_gravity_potential(density_particle))
            on_blob = np.array([float((cp.asarray(blob) * field[d]).sum()) for d in range(3)])
            assert np.linalg.norm(a + on_blob) < 1e-12 * np.linalg.norm(a), "action-reaction particle <-> smooth density"
    print("PASS: Gaussian-shaped particles on the periodic mesh: no wrong-sign force, accurate pairs and smooth fields, exact symmetry and reciprocity")


if __name__ == "__main__":
    main()

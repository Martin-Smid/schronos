"""Check: gravity between N-body particles with the production ISOLATED Poisson solver (zero padding + Green function, fourth-order finite
difference gradient, bare CIC particles; the Gaussian particle filter is a periodic-gravity device and is not applied here).
Direct check of the isolated path, N = 64, dx = 1, G = 1, particles of mass 1, reference = Newton 1/r^2 (no periodic images). Pairs are centred
near the middle of the box (at least 12 dx from every face) in 36 orientations per separation: the three axes, the face and body diagonals, (1,2,3)
and 30 random ones; sub-cell positions are random. Everything goes through Evolution's gravity path (_compute_total_density -> potential -> force grids).
    1) the particles are not filtered (the density is the bare CIC density),
    2) sign: every pair attracts (a1 . n > 0) for r = 2 ... 24 dx,
    3) radial a1.n / Newton and transverse |a1 - (a1.n) n| / Newton within the bounds below (measured on this setup: radial 0.94 ... 1.51 at 2 dx,
       0.89 ... 1.05 at 3 dx, 0.96 ... 1.05 at 4 dx, 0.99 ... 1.02 at 6 and 8 dx, 0.996 ... 1.009 at >= 12 dx; transverse 0.145, 0.096, 0.029, 0.027, 0.009,
       0.018, 0.001, 0.001 for r = 2, 3, 4, 6, 8, 12, 16, 24; the bounds are 1.5 ... 2 x the measured spread),
    4) self-force of a single particle at two off-node positions: round-off (1e-16 against 1.6e-2 of Newton at 8 dx),
    5) pair symmetry |a1 + a2| / |a1| < 1e-12 (measured <= 2e-13)."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_particle_filter_force import build, node_to_position

# separation (dx): (radial lower, radial upper, transverse upper)
BOUNDS = {2: (0.6, 1.8, 0.25), 3: (0.75, 1.2, 0.15), 4: (0.93, 1.07, 0.05), 6: (0.97, 1.04, 0.05), 8: (0.97, 1.04, 0.03),
          12: (0.99, 1.02, 0.03), 16: (0.99, 1.02, 0.01), 24: (0.99, 1.02, 0.01)}


def main():
    rng = np.random.default_rng(3)
    with TemporaryDirectory() as root:
        sim, bodies = build(root, boundary="isolated")
        prop = sim.propagator

        def acceleration(nodes):
            bodies.positions = cp.asarray(node_to_position(nodes))
            bodies.invalidate_density_cache()
            density = sim.evolution._compute_total_density([])
            grids = prop.compute_force_grids_from_potential(prop.compute_gravity_potential(density))
            return density, cp.asnumpy(bodies._interpolate_force_trilinear(*grids.for_particles()))

        density, _ = acceleration(np.array([[30.3, 31.2, 32.7], [38.1, 33.3, 29.6]]))
        assert bool(cp.array_equal(density, bodies.deposit_to_grid())), "isolated gravity must use the bare CIC density"
        print("  1) isolated gravity: bare CIC particles (no filter)")

        directions = [np.array(d, float) / np.linalg.norm(d) for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 2, 3)]]
        directions += [v / np.linalg.norm(v) for v in rng.normal(size=(30, 3))]
        for r, (low, high, transverse_max) in BOUNDS.items():
            radial, transverse, symmetry = [], [], []
            for d in directions:
                centre = np.full(3, 32.0) + rng.uniform(-6, 6, 3)
                nodes = np.array([centre - 0.5 * r * d, centre + 0.5 * r * d])
                _, a = acceleration(nodes)
                newton = 1.0 / r ** 2
                radial.append(a[0] @ d / newton)
                transverse.append(np.linalg.norm(a[0] - (a[0] @ d) * d) / newton)
                symmetry.append(np.linalg.norm(a.sum(axis=0)) / np.linalg.norm(a[0]))
            print(f"  r = {r:2d} dx: radial {min(radial):.3f} ... {max(radial):.3f}, transverse max {max(transverse):.3f}, pair symmetry max {max(symmetry):.1e}")
            assert min(radial) > 0.0, f"r = {r}: a pair repels"
            assert low <= min(radial) and max(radial) <= high, f"r = {r}: radial ratio outside [{low}, {high}]"
            assert max(transverse) <= transverse_max, f"r = {r}: transverse error {max(transverse):.3f} > {transverse_max}"
            assert max(symmetry) < 1e-12, f"r = {r}: pair symmetry {max(symmetry):.1e}"

        for position in ([32.37, 31.62, 32.81], [20.1, 40.3, 28.7]):
            _, a = acceleration(np.array([position]))
            print(f"  self-force {np.linalg.norm(a[0]):.1e}")
            assert np.linalg.norm(a[0]) < 1e-13, "self-force of an isolated particle"
    print("PASS: isolated gravity of particles: sign, radial and transverse error, self-force, pair symmetry")


if __name__ == "__main__":
    main()

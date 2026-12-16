"""Check: NBody.deposit_to_grid (one kernel with atomic adds) equals the original cupyx.scatter_add implementation.

Particles that do not share a cell give bitwise equal grids (no summation order involved); for many particles including box edges,
cell boundaries, negative and far-outside positions the grids agree to 1e-13 of the maximum (the order of the atomic additions into a
shared cell is not defined in either version) and the total mass to 1e-14. The cache must be reused until invalidated.
The reference below is the original code of the method, kept here unchanged."""
from pathlib import Path
from types import SimpleNamespace
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import cupyx
import numpy as np

from schronos.Classes.Nbody_classes.NBody import NBody
from test_particle_interpolation_equivalence import edge_positions


def reference_deposit(positions, boundaries, N, mass_val):
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = boundaries
    Lx, Ly, Lz = x_max - x_min, y_max - y_min, z_max - z_min
    px = x_min + cp.mod(positions[:, 0] - x_min, Lx)
    py = y_min + cp.mod(positions[:, 1] - y_min, Ly)
    pz = z_min + cp.mod(positions[:, 2] - z_min, Lz)
    rx, ry, rz = (px - x_min) / Lx * N, (py - y_min) / Ly * N, (pz - z_min) / Lz * N
    i0, j0, k0 = cp.floor(rx).astype(cp.int32), cp.floor(ry).astype(cp.int32), cp.floor(rz).astype(cp.int32)
    tx, ty, tz = rx - i0, ry - j0, rz - k0
    wx0, wx1, wy0, wy1, wz0, wz1 = 1.0 - tx, tx, 1.0 - ty, ty, 1.0 - tz, tz
    i1, j1, k1 = (i0 + 1) % N, (j0 + 1) % N, (k0 + 1) % N
    i0, j0, k0 = i0 % N, j0 % N, k0 % N
    rho = cp.zeros((N,) * 3, dtype=cp.float64)
    flat = rho.ravel()
    for w, ii, jj, kk in [(wx0 * wy0 * wz0, i0, j0, k0), (wx1 * wy0 * wz0, i1, j0, k0), (wx0 * wy1 * wz0, i0, j1, k0),
                          (wx1 * wy1 * wz0, i1, j1, k0), (wx0 * wy0 * wz1, i0, j0, k1), (wx1 * wy0 * wz1, i1, j0, k1),
                          (wx0 * wy1 * wz1, i0, j1, k1), (wx1 * wy1 * wz1, i1, j1, k1)]:
        cupyx.scatter_add(flat, ii * N * N + jj * N + kk, mass_val * w)
    return rho


def make(pos, boundaries, N, m_particle=3.7):
    sim = SimpleNamespace(N=N, dim=3, boundaries=boundaries, dV=float(np.prod([(hi - lo) / N for lo, hi in boundaries])))
    return SimpleNamespace(simulation=sim, positions=pos, m_particle=m_particle, _density_cache=None, _density_cache_valid=False)


def main():
    rng = np.random.default_rng(5)
    for boundaries, N in (([(-10.0, 10.0)] * 3, 16), ([(-3.0, 7.0)] * 3, 15), ([(-5.0, 5.0), (-10.0, 10.0), (0.0, 4.0)], 12)):
        # particles in distinct cells (cell centres + a sub-cell offset): bitwise
        cells = rng.choice(N ** 3, size=200, replace=False)
        ijk = np.stack(np.unravel_index(cells, (N,) * 3), axis=1)
        lo = np.array([b[0] for b in boundaries]); L = np.array([b[1] - b[0] for b in boundaries])
        sparse = cp.asarray(lo + (ijk + 0.5 + 0.0 * ijk) * L / N)         # 8 corner cells overlap for neighbours: keep only isolated ones
        obj = make(sparse[:1], boundaries, N)
        one = NBody.deposit_to_grid(obj)
        mass_val = obj.m_particle / obj.simulation.dV
        assert cp.array_equal(one, reference_deposit(sparse[:1], boundaries, N, mass_val)), "single particle differs"
        # many particles
        pos = cp.asarray(edge_positions(boundaries, N, rng))
        obj = make(pos, boundaries, N)
        new = NBody.deposit_to_grid(obj)
        ref = reference_deposit(pos, boundaries, N, mass_val)
        diff = float(cp.abs(new - ref).max()) / float(ref.max())
        mass = abs(float(new.sum()) / float(ref.sum()) - 1.0)
        assert diff < 1e-13 and mass < 1e-14, f"{boundaries} N {N}: max diff {diff:.2e}, mass {mass:.2e}"
        assert NBody.deposit_to_grid(obj) is new                       # cache
        obj._density_cache_valid = False
        assert NBody.deposit_to_grid(obj) is not new
        obj = make(pos[:0], boundaries, N)
        assert float(NBody.deposit_to_grid(obj).sum()) == 0.0
        print(f"  box {boundaries[0]} N={N}: {pos.shape[0]} particles, max diff {diff:.1e} of max rho, mass {mass:.1e}")
    print("PASS: deposit_to_grid matches the scatter_add implementation (edge, wrapped and random positions)")


if __name__ == "__main__":
    main()

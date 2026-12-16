"""Check: NBody._interpolate_force_trilinear (the optimised form) equals the original 24-gather implementation bit for bit, also for
positions on the box edges, on cell boundaries, negative, a few ULPs from an edge, and far outside the periodic box (wrap), in a
centred cube, an off-centre cube and a non-cubic box. Non-finite positions must give non-finite forces (no out-of-range read).

The reference below is the original code of the method, kept here unchanged."""
from pathlib import Path
from types import SimpleNamespace
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.NBody import NBody


def reference_interpolation(positions, boundaries, N, Fx_grid, Fy_grid, Fz_grid):
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = boundaries
    Lx, Ly, Lz = x_max - x_min, y_max - y_min, z_max - z_min
    px = x_min + cp.mod(positions[:, 0] - x_min, Lx)
    py = y_min + cp.mod(positions[:, 1] - y_min, Ly)
    pz = z_min + cp.mod(positions[:, 2] - z_min, Lz)
    rx, ry, rz = (px - x_min) / Lx * N, (py - y_min) / Ly * N, (pz - z_min) / Lz * N
    i0, j0, k0 = cp.floor(rx).astype(cp.int32), cp.floor(ry).astype(cp.int32), cp.floor(rz).astype(cp.int32)
    tx, ty, tz = rx - i0, ry - j0, rz - k0
    i1, j1, k1 = (i0 + 1) % N, (j0 + 1) % N, (k0 + 1) % N
    i0, j0, k0 = i0 % N, j0 % N, k0 % N

    def trilinear(g):
        c000, c100, c010, c110 = g[i0, j0, k0], g[i1, j0, k0], g[i0, j1, k0], g[i1, j1, k0]
        c001, c101, c011, c111 = g[i0, j0, k1], g[i1, j0, k1], g[i0, j1, k1], g[i1, j1, k1]
        c00 = c000 * (1.0 - tx) + c100 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tz) + c1 * tz

    forces = cp.zeros((positions.shape[0], 3), dtype=cp.float64)
    forces[:, 0], forces[:, 1], forces[:, 2] = trilinear(Fx_grid), trilinear(Fy_grid), trilinear(Fz_grid)
    return forces


def edge_positions(boundaries, N, rng):
    """Random positions plus the nasty ones, per axis: edges, cell boundaries, +-1e-18, a few ULPs around the edges, wraps."""
    n_random = 4000
    cols = []
    for lo, hi in boundaries:
        L = hi - lo
        special = [lo, hi, lo + L, lo - L, hi + L, lo + 0.5 * L, 0.0, -0.0, -1e-18, 1e-18, lo - 1e-18, hi - 1e-18, hi + 1e-18,
                   lo + L / N, lo + (N - 1) * L / N, hi - L / N, lo - 3.7 * L, hi + 5.3 * L, 123.456 * L + lo]
        for edge in (lo, hi):
            v = edge
            for _ in range(3):
                v = np.nextafter(v, np.inf)
                special.append(v)
            v = edge
            for _ in range(3):
                v = np.nextafter(v, -np.inf)
                special.append(v)
        special += [lo + i * L / N for i in range(N)]
        special += [lo + (i + 0.5) * L / N for i in range(N)]
        cols.append(np.asarray(special))
    n_special = min(len(c) for c in cols)
    special = np.stack([c[:n_special] for c in cols], axis=1)
    mixed = np.stack([np.roll(c, 7)[:n_special] for c in cols], axis=1)
    rand = np.stack([rng.uniform(lo - 1.5 * (hi - lo), hi + 1.5 * (hi - lo), n_random) for lo, hi in boundaries], axis=1)
    return np.concatenate([special, mixed, rand])


def main():
    rng = np.random.default_rng(11)
    for boundaries, N in (([(-10.0, 10.0)] * 3, 16), ([(-3.0, 7.0)] * 3, 15), ([(-5.0, 5.0), (-10.0, 10.0), (0.0, 4.0)], 12)):
        pos = cp.asarray(edge_positions(boundaries, N, rng))
        grids = [cp.asarray(rng.standard_normal((N, N, N))) for _ in range(3)]
        stub = SimpleNamespace(simulation=SimpleNamespace(N=N, boundaries=boundaries), positions=pos, N=pos.shape[0])
        new = NBody._interpolate_force_trilinear(stub, *grids)
        ref = reference_interpolation(pos, boundaries, N, *grids)
        assert new.shape == ref.shape == (pos.shape[0], 3) and new.dtype == cp.float64 and new.flags.c_contiguous
        assert cp.array_equal(new, ref), f"boundaries {boundaries}, N {N}: max |diff| {float(cp.abs(new - ref).max()):.3g}"
        if boundaries[0] == (-10.0, 10.0):                      # a single particle and an empty set
            stub.positions, stub.N = pos[:1], 1
            assert cp.array_equal(NBody._interpolate_force_trilinear(stub, *grids), ref[:1])
            stub.positions, stub.N = pos[:0], 0
            assert NBody._interpolate_force_trilinear(stub, *grids).shape == (0, 3)
        print(f"  box {boundaries[0]} N={N}: {pos.shape[0]} positions, bitwise equal to the original")
    # non-finite positions: non-finite force, no crash
    stub = SimpleNamespace(simulation=SimpleNamespace(N=8, boundaries=[(-1.0, 1.0)] * 3),
                           positions=cp.asarray([[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [0.1, 0.2, 0.3]]), N=3)
    out = cp.asnumpy(NBody._interpolate_force_trilinear(stub, *[cp.ones((8, 8, 8))] * 3))
    assert not np.isfinite(out[0]).all() and not np.isfinite(out[1]).all() and np.isfinite(out[2]).all(), out
    print("PASS: interpolation is bitwise equal to the original on random, edge and wrapped positions")


if __name__ == "__main__":
    main()

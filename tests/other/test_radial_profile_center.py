"""Test: Diagnostics.compute_radial_profile counts the central cell (r = 0).

The cell (ix, iy, iz), i.e. the density maximum the profile is centred on, belongs to the first bin (0, RADIAL_PROFILE_R_MIN].
Checks (N = 16, 3D, rho = a delta of 50 in the centre cell on a known smooth background)
    1) the first returned bin is the centre cell: centre = RADIAL_PROFILE_R_MIN / 2, density = rho[centre],
    2) sums and cell counts of all bins agree with an independent NumPy loop; every cell with r <= max_radius is counted once,
    3) all other bins are identical to the old formula (searchsorted - 1 without the r = 0 fix)."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Diagnostics_Class import RADIAL_PROFILE_R_MIN
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

N_GRID, NBINS = 16, 250


def build(root):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=N_GRID, total_time=4e-3, h=1e-3, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, m_s=2.5e-22, output_root=root)
        sim.add_wave_vector(Wave_vector_class(packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[0, 0, 0],
                                              spin=0, desired_soliton_mass=5e7))
        sim.initialize_simulation()
    return sim


def main():
    tmp = tempfile.mkdtemp(prefix="radial_profile_test_")
    try:
        sim = build(tmp)
        diag = sim.evolution.diagnostics
        centre = (8, 8, 8)
        index = np.indices((N_GRID,) * 3)
        rho = 2.0 + 0.1 * np.sin(index[0] + 2.0 * index[1] + 3.0 * index[2])
        rho[centre] = 50.0
        centers, avg = diag.compute_radial_profile(cp.asarray(rho), *centre, Nbins=NBINS)
        centers, avg = np.asarray(centers), np.asarray(avg)

        # independent geometry: minimum-image distance from the centre cell
        box = 19.2
        coords = [cp.asnumpy(g) for g in sim.grids]
        r = np.sqrt(sum((lambda d: d - box * np.round(d / box))(c - c[centre]) ** 2 for c in coords)).ravel()
        values = rho.ravel()
        max_radius = 0.95 * 0.5 * box
        bins = np.concatenate(([0.0], np.geomspace(RADIAL_PROFILE_R_MIN, max_radius, NBINS)))

        # 1) centre cell
        assert np.isclose(centers[0], 0.5 * RADIAL_PROFILE_R_MIN) and avg[0] == 50.0, f"first bin {centers[0]}, {avg[0]}: centre cell missing"

        # 2) independent loop; bin 0 holds r = 0 only (cell size 1.2 >> RADIAL_PROFILE_R_MIN)
        expected_centers, expected_avg, counted = [], [], 0
        for i in range(NBINS):
            mask = (r > bins[i]) & (r <= bins[i + 1]) if i else (r >= 0.0) & (r <= bins[1])
            if mask.any():
                expected_centers.append(0.5 * (bins[i] + bins[i + 1]))
                expected_avg.append(values[mask].mean())
                counted += int(mask.sum())
        assert counted == int((r <= max_radius).sum()), "cells counted in the profile != cells with r <= max_radius"
        assert np.allclose(centers, expected_centers, rtol=1e-13, atol=0) and np.allclose(avg, expected_avg, rtol=1e-12, atol=0), \
            "profile differs from the independent NumPy loop"

        # 3) every bin except the first is what the old formula gave
        index_old = np.searchsorted(bins, r) - 1
        inside = (index_old >= 0) & (index_old < NBINS)
        counts = np.bincount(index_old[inside], minlength=NBINS)
        sums = np.bincount(index_old[inside], weights=values[inside], minlength=NBINS)
        filled = counts > 0
        old_centers, old_avg = (0.5 * (bins[:-1] + bins[1:]))[filled], sums[filled] / counts[filled]
        assert np.array_equal(centers[1:], old_centers) and np.array_equal(avg[1:], old_avg), "bins other than the first changed"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: radial profile counts the central cell in the first bin, other bins unchanged")


if __name__ == "__main__":
    main()

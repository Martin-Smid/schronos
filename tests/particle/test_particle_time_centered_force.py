"""Test: with Simulation_Class.baryon_time_centered_force = True particles feel a force centred in time, so the orbit
in a time-varying source is second order in the step h (the frozen force of test_particle_breathing_soliton is first order).

Same setup as test_particle_breathing_soliton.py (test particle in the core of a breathing soliton, self-convergence
against the finest h). With the frozen force the apparent order is 1.2 and 1.6 (mean ~1.4) and the error at h = 4e-4 is
1.3e-3 r0; for a true order 2 the apparent order is ~2.1 and ~2.3.

Checks
    1) second order before a cell crossing and over overlapping factor-four
       refinements of the full orbit (CIC has discontinuous spatial derivatives),
    2) the mean apparent order is at least MIN_MEAN_ORDER,
    3) the position error at h = 4e-4 is at least 4x smaller than with the frozen force (MAX_ERROR)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import numpy as np

import test_particle_breathing_soliton as frozen
from schronos.Classes.Simulation_Class import Simulation_Class

MIN_MEAN_ORDER = 1.8            # frozen force: ~1.4, a second-order scheme: ~2.2
MAX_ERROR = 3.0e-4              # frozen force: 1.3e-3 r0 at h = 4e-4 (multiples of r0)


def main():
    previous = Simulation_Class.baryon_time_centered_force
    Simulation_Class.baryon_time_centered_force = True
    try:
        reference = frozen.run_orbit(frozen.H_REFERENCE)
        print(f"time-centred force, reference h = {frozen.H_REFERENCE:.1e} ({len(reference) - 1} steps)")
        print(f"\n{'h [Gyr]':>10} {'steps':>7} {'max position error / r0':>24} {'apparent order':>14}")

        orbits = []
        errors = []
        for h in frozen.H_LIST:
            orbit = frozen.run_orbit(h)
            orbits.append(orbit)
            stride = int(round(h / frozen.H_REFERENCE))
            difference = np.linalg.norm(orbit - reference[::stride][: len(orbit)], axis=1)
            errors.append(float(difference.max() / frozen.R0))
            order = np.log2(errors[-2] / errors[-1]) if len(errors) > 1 else float("nan")
            print(f"{h:>10.1e} {len(orbit) - 1:>7} {errors[-1]:>24.3e} {order:>14.2f}")
        finer = frozen.run_orbit(frozen.H_REFERENCE / 2)
    finally:
        Simulation_Class.baryon_time_centered_force = previous

    levels = orbits + [reference, finer]
    # The first 0.01 Gyr lies inside one interpolation cell in the orbital
    # plane. Verify this on every trajectory, including intermediate samples.
    smooth = []
    for i, trajectory in enumerate(levels):
        assert len(trajectory) == (len(levels[0]) - 1) * 2**i + 1
        segment = trajectory[:int(round(0.01 / frozen.H_LIST[0])) * 2**i + 1]
        cells = np.floor((segment[:, :2] + frozen.BOX) * frozen.N_GRID / (2 * frozen.BOX))
        assert np.all(cells == cells[0]), "smooth window crosses a CIC boundary"
        smooth.append(segment)
    local = frozen.adjacent_orders(smooth)
    np.testing.assert_allclose(local, 2, atol=0.3, rtol=0)
    assert np.max(np.abs(np.diff(local))) < 0.15, local

    # Across cells, crossing times move relative to the step boundaries.
    # Report every ratio and require decreasing errors on every refinement.
    # Test both log2(D_h / D_(h/4))/2 estimates without a shared reference.
    orders = frozen.adjacent_orders(levels)
    assert np.all(orders > 0), orders
    windows = (orders[:-1] + orders[1:]) / 2
    print("Full-orbit factor-four orders:", windows)
    np.testing.assert_allclose(windows, 2, atol=0.3, rtol=0)
    assert abs(windows[1] - windows[0]) < 0.15, windows
    mean_order = float(np.log2(errors[0] / errors[-1]) / (len(errors) - 1))
    print(f"mean apparent order: {mean_order:.2f}")
    assert mean_order >= MIN_MEAN_ORDER, f"apparent order {mean_order:.2f} is below {MIN_MEAN_ORDER}: the force is not centred in time"
    assert errors[0] < MAX_ERROR, f"position error {errors[0]:.2e} r0 at h = {frozen.H_LIST[0]:.0e} is above {MAX_ERROR}"
    print(f"PASS: time-centred force gives apparent order {mean_order:.2f}, error {errors[0]:.1e} r0 at h = {frozen.H_LIST[0]:.0e}")


if __name__ == "__main__":
    main()

"""Check yt slice orientation and projected surface density on a non-cubic grid."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plots.plot_from_snapshot import yt_map


def test_yt_snapshot():
    simulation = {
        "boundaries": [[-2, 5], [2, 5], [0, 2]],
        "sim_units": {"mUnits": "Msun", "dUnits": "kpc"},
        "use_units": True,
    }
    cube = np.arange(7 * 6 * 5, dtype=float).reshape(7, 6, 5) + 1
    plane = cube[:, :, 1]
    result = yt_map(plane, cube.shape, simulation, 1, False)
    np.testing.assert_allclose(result, plane, rtol=1e-10)
    surface = yt_map(cube, cube.shape, simulation, None, True)
    np.testing.assert_allclose(surface, cube.sum(axis=2) * (2 / 5), rtol=1e-10)


if __name__ == "__main__":
    test_yt_snapshot()
    print("PASS: yt slice and projection")

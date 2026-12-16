"""Plot Scribe radial density profiles on logarithmic axes."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from ._common import finish, runs
else:
    from _common import finish, runs


PROFILE_PREFIX = "density_data_at_time_"
PROFILE_PATTERN = f"density_profiles/{PROFILE_PREFIX}*.csv"


def load_profile(run, requested_time):
    """Return the time and positive, finite bins for the selected profile."""
    candidates = []
    for path in sorted(run.glob(PROFILE_PATTERN)):
        if not path.is_file():
            continue
        try:
            time = float(path.stem.removeprefix(PROFILE_PREFIX))
        except ValueError:
            continue
        if math.isfinite(time):
            candidates.append((time, path))

    if not candidates:
        raise ValueError(f"No dated density profiles in {run / 'density_profiles'}")
    if requested_time is None:
        time, path = max(candidates, key=lambda candidate: candidate[0])
    else:
        time, path = min(
            candidates, key=lambda candidate: (abs(candidate[0] - requested_time), candidate[0])
        )

    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1, encoding="utf-8-sig")
    if not {"radius", "density"}.issubset(data.dtype.names or ()):
        raise ValueError(f"Expected radius and density columns in {path}")
    radius, density = data["radius"], data["density"]
    valid = np.isfinite(radius) & np.isfinite(density) & (radius > 0) & (density > 0)
    if not valid.any():
        raise ValueError(f"No positive, finite radius and density pairs in {path}")
    return time, radius[valid], density[valid]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path, help="Simulation output directories")
    parser.add_argument(
        "--time", type=float, help="Select the profile nearest this time in each run (default: latest)"
    )
    parser.add_argument("--output", type=Path, help="Output image path")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    args = parser.parse_args(argv)
    if args.time is not None and not math.isfinite(args.time):
        parser.error("--time must be finite")

    try:
        directories = runs(args.directories, PROFILE_PATTERN)
        profiles = [load_profile(run, args.time) for run in directories]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for run, (time, radius, density) in zip(directories, profiles):
        axis.scatter(radius, density, s=12, label=f"{run.name} (t = {time:.6g})")
    axis.set(
        xscale="log", yscale="log", xlabel="Radius [simulation units]",
        ylabel="Mean density [simulation units]", title="Radial density profiles",
    )
    axis.legend()
    finish(fig, args.output or directories[0] / "density_profile.png", not args.no_show)


if __name__ == "__main__":
    main()

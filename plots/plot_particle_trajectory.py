"""Plot a tracked particle from Scribe's particle_trajectory.csv."""

import argparse
from pathlib import Path

if __package__:
    from ._common import finish, runs
    from .trajectory_plotting import has_trajectory, load_trajectory, plot_trajectory
else:
    from _common import finish, runs
    from trajectory_plotting import has_trajectory, load_trajectory, plot_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Simulation run directory")
    parser.add_argument("--plane", choices=("xy", "xz", "yz"), help="Project onto a coordinate plane")
    parser.add_argument("--output", type=Path, help="Output image path")
    parser.add_argument("--no-show", action="store_true", help="Save without displaying the figure")
    args = parser.parse_args()

    filename = "particle_trajectory.csv"
    try:
        for directory in runs([args.directory] if args.directory else [],
                              lambda run: has_trajectory(run / filename)):
            columns, data = load_trajectory(directory / filename)
            if columns not in (("time", "x"), ("time", "x", "y"), ("time", "x", "y", "z")):
                raise ValueError(f"{directory / filename}: expected time and the recorded x, y, z coordinates")
            figure = plot_trajectory(data[:, 0], data[:, 1:], columns[1:], "Particle trajectory", args.plane)
            output = args.output or directory / "particle_trajectory.png"
            finish(figure, output, show=not args.no_show)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

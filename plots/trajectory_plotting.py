"""Plot the density maximum from Scribe's max_locations.txt."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from ._common import finish, runs
else:
    from _common import finish, runs


def has_trajectory(path):
    """Check that the trajectory contains at least one data row."""
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as file:
        next(file, None)
        return any(line.split("#", 1)[0].strip() for line in file)


def load_trajectory(path):
    """Read column names and numeric rows, including a one-sample trajectory."""
    if not has_trajectory(path):
        raise ValueError(f"{path}: no trajectory samples")
    with path.open(encoding="utf-8-sig") as file:
        columns = tuple(column.strip() for column in next(file).lstrip("# ").split(","))
        data = np.loadtxt(file, delimiter=",", ndmin=2)
    if data.shape[1] != len(columns) or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected one finite value per column")
    return columns, data


def plot_trajectory(time, positions, labels, title, plane=None):
    if plane:
        plane_labels = tuple(label for axis in plane for label in labels if label[-1] == axis)
        if len(plane_labels) != 2:
            raise ValueError(f"The {plane} plane requires both coordinates")
        positions = positions[:, [labels.index(label) for label in plane_labels]]
        labels = plane_labels

    dimension = len(labels)
    figure = plt.figure(layout="constrained")
    ax = figure.add_subplot(projection="3d" if dimension == 3 else None)
    if dimension == 1:
        coordinates = (time, positions[:, 0])
        ax.set(xlabel="Time", ylabel=labels[0])
    else:
        coordinates = tuple(positions.T)
        ax.set(xlabel=labels[0], ylabel=labels[1])
        if dimension == 2:
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.set_zlabel(labels[2])
            centers = (positions.min(axis=0) + positions.max(axis=0)) / 2
            half_span = 0.55 * np.ptp(positions, axis=0).max() or 0.5
            ax.set_box_aspect((1, 1, 1))
            for center, set_limits in zip(centers, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                set_limits(center - half_span, center + half_span)

    ax.plot(*coordinates, linewidth=1.25, color="0.5")
    if dimension > 1:
        samples = ax.scatter(*coordinates, c=time, s=12)
        figure.colorbar(samples, ax=ax, label="Time")
    ax.scatter(*(axis[0] for axis in coordinates), marker="o", facecolors="none",
               edgecolors="black", s=70, label="Start")
    if len(time) > 1:
        ax.scatter(*(axis[-1] for axis in coordinates), marker="s", facecolors="none",
                   edgecolors="black", s=70, label="End")
    ax.set_title(title)
    ax.grid(False)
    ax.legend()
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Simulation run directory")
    parser.add_argument("--plane", choices=("xy", "xz", "yz"), help="Project onto a coordinate plane")
    parser.add_argument("--coords", choices=("physical", "index"), default="physical",
                        help="Plot physical coordinates or grid indices")
    parser.add_argument("--output", type=Path, help="Output image path")
    parser.add_argument("--no-show", action="store_true", help="Save without displaying the figure")
    args = parser.parse_args()

    filename = "max_locations.txt"
    try:
        for directory in runs([args.directory] if args.directory else [],
                              lambda run: has_trajectory(run / filename)):
            columns, data = load_trajectory(directory / filename)
            dimension = (len(columns) - 1) // 2
            axes = tuple("xyz"[:dimension])
            indices = tuple("i" + axis for axis in axes)
            if dimension not in (1, 2, 3) or columns != ("time", *indices, *axes):
                raise ValueError(f"{directory / filename}: expected time, grid indices, and physical coordinates")
            if args.coords == "index":
                positions, labels = data[:, 1:dimension + 1], indices
            else:
                positions, labels = data[:, dimension + 1:], axes
            figure = plot_trajectory(data[:, 0], positions, labels, "Density maximum trajectory", args.plane)
            output = args.output or directory / "max_trajectory.png"
            finish(figure, output, show=not args.no_show)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

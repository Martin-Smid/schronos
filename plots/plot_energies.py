"""Plot the energy history and conservation diagnostics recorded by Scribe."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from ._common import finish, runs
else:
    from _common import finish, runs


ENERGY_TERMS = (
    ("E_total", "Total", "-"),
    ("K_total", "Kinetic", "--"),
    ("W", "Potential and interaction", "-."),
    ("U_iso", "Gas internal", ":"),
)
KINETIC_TERMS = (
    ("K_flow", "Wave flow", "-"),
    ("U_quantum", "Quantum pressure", "--"),
    ("K_baryons", "Baryons", "-."),
)


def energy_file(run):
    """Find the preferred energy log with at least one data row."""
    for name in ("energy.csv", "energy.txt"):
        path = run / name
        if path.is_file():
            with path.open("rb") as stream:
                next(stream, None)
                if any(line.strip() for line in stream):
                    return path
    return None


def load_energy(run):
    path = energy_file(run)
    if path is None:
        raise FileNotFoundError(f"No energy records in {run}")

    data = np.genfromtxt(
        path, delimiter=",", names=True, ndmin=1, deletechars="", encoding="utf-8-sig"
    )
    if "time" not in (data.dtype.names or ()):
        raise ValueError(f"Expected a time column in {path}")
    data = data[np.isfinite(data["time"])]
    if not data.size:
        raise ValueError(f"No finite energy times in {path}")
    return {name: data[name] for name in data.dtype.names}


def plot_series(axis, time, values, label, color, linestyle="-"):
    if values is None:
        return
    finite = np.isfinite(values)
    if finite.any():
        axis.plot(
            time, np.where(finite, values, np.nan), label=label, color=color,
            linestyle=linestyle, marker="o" if finite.sum() == 1 else None,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path, help="Simulation output directories")
    parser.add_argument("--output", type=Path, help="Output image path")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    args = parser.parse_args(argv)

    try:
        directories = runs(args.directories, lambda run: energy_file(run) is not None)
        histories = [load_energy(run) for run in directories]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    fig, ((energy, kinetic), (change, ratio)) = plt.subplots(
        2, 2, figsize=(12, 8), sharex=True, layout="constrained"
    )
    for index, (run, history) in enumerate(zip(directories, histories)):
        time = history["time"]
        color = f"C{index % 10}"
        for axis, terms in ((energy, ENERGY_TERMS), (kinetic, KINETIC_TERMS)):
            for term_index, (column, label, linestyle) in enumerate(terms):
                series_label = f"{run.name} · {label}" if len(directories) > 1 else label
                series_color = color if len(directories) > 1 else f"C{term_index}"
                plot_series(axis, time, history.get(column), series_label, series_color, linestyle)

        conserved = history.get("E_tot_cons")
        if conserved is not None and np.isfinite(conserved[0]) and conserved[0] != 0:
            baseline = conserved[0]
            plot_series(change, time, (conserved - baseline) / abs(baseline), run.name, color)
        plot_series(ratio, time, history.get("W_over_E", history.get("W/|E|")), run.name, color)

    energy.set(title="Energy history", ylabel="Energy [simulation units]")
    kinetic.set(title="Kinetic energy components", ylabel="Energy [simulation units]")
    change.set(title="Conservation", ylabel=r"$(E_{\mathrm{cons}} - E_{\mathrm{cons},0}) / |E_{\mathrm{cons},0}|$")
    ratio.set(title="Potential and interaction energy ratio", ylabel=r"$W / |E_{\mathrm{total}}|$")
    for axis in (change, ratio):
        axis.set_xlabel("Time [simulation units]")
    for axis in (energy, kinetic, change, ratio):
        if axis.lines:
            axis.legend(fontsize="small")
        else:
            axis.text(0.5, 0.5, "No data available", transform=axis.transAxes, ha="center")
    finish(fig, args.output or directories[0] / "energy.png", not args.no_show)


if __name__ == "__main__":
    main()

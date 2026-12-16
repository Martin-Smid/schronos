"""Plot a density snapshot from a Schronos run using NumPy and Matplotlib."""

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from ._common import runs, finish
else:
    from _common import runs, finish


SNAPSHOT = re.compile(
    r"(total_density|baryons|wf_(\d+))_snapshot(?:_step_(\d+))?"
    r"_at_time_([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\.npy"
)
LABELS = {"all": "Total density", "baryons": "Baryon density", "uldm": "ULDM density"}


def snapshot_frames(directory):
    """Group fields by numeric time and adaptive step."""
    frames = {}
    for path in sorted(directory.glob("*_snapshot*_at_time_*.npy")):
        match = SNAPSHOT.fullmatch(path.name)
        if match is None:
            continue
        name, wave, step, time = match.groups()
        time = float(time)
        if path.is_file() and math.isfinite(time):
            key = time, int(step) if step is not None else -1
            frames.setdefault(key, {})[int(wave) if wave is not None else name] = path
    return frames


def snapshot_fields(frames, component, config):
    """List the fields needed for each frame that supports the chosen component."""
    wave_config = config.get("wave_functions", [])
    wave_indices = set(range(len(wave_config)))
    wave_indices.update(key for frame in frames.values() for key in frame if isinstance(key, int))
    has_baryons = bool(config.get("components")) or any("baryons" in frame for frame in frames.values())
    available = {}

    for key, frame in frames.items():
        if component == "all" and "total_density" in frame:
            available[key] = [(frame["total_density"], None)]
            continue
        if component == "baryons":
            if "baryons" in frame:
                available[key] = [(frame["baryons"], None)]
            continue
        if not wave_indices.issubset(frame) or (component == "all" and has_baryons and "baryons" not in frame):
            continue

        fields = []
        for index in sorted(wave_indices):
            wave = wave_config[index] if index < len(wave_config) else {}
            multiplicity = wave.get("multiplicity")
            fields.append((frame[index], 1 if multiplicity is None else multiplicity))
        if component == "all" and "baryons" in frame:
            fields.append((frame["baryons"], None))
        if fields:
            available[key] = fields
    return available


def read_density(fields, z_index=None):
    """Read an XY plane for 3D snapshots and the full array otherwise."""
    density = None
    shape = None
    for path, multiplicity in fields:
        data = np.load(path, mmap_mode="r")
        if data.ndim not in (1, 2, 3) or not all(data.shape):
            raise ValueError(f"{path.name} must contain a nonempty 1D, 2D, or 3D grid")
        if shape is None:
            shape = data.shape
            if z_index is not None and (data.ndim != 3 or not 0 <= z_index < shape[2]):
                raise ValueError(f"--z-index {z_index} is invalid for grid shape {shape}")
            if data.ndim == 3 and z_index is None:
                z_index = shape[2] // 2
        if data.shape != shape:
            raise ValueError(f"{path.name} has shape {data.shape}, expected {shape}")
        plane = data[:, :, z_index] if data.ndim == 3 else data
        if multiplicity is None:
            contribution = np.array(plane, dtype=np.float64)
        else:
            contribution = np.asarray(np.abs(plane * multiplicity), dtype=np.float64)
            np.square(contribution, out=contribution)
        if density is None:
            density = contribution
        else:
            density += contribution
    return density, shape


def plot_density(density, shape, component, key, simulation, z_index=None):
    time, step = key
    boundaries = simulation.get("boundaries")
    coordinates = [
        np.linspace(*boundaries[axis], size, endpoint=False) if boundaries else np.arange(size)
        for axis, size in enumerate(shape)
    ]
    units = simulation.get("sim_units", {}) if simulation.get("use_units") else {}
    length_unit = units.get("dUnits") if boundaries else None
    axis_suffix = "" if boundaries else " index"
    axis_unit = f" [{length_unit}]" if length_unit else ""
    title = f"{LABELS[component]} at t = {time}"
    if step >= 0:
        title += f", step {step}"
    if len(shape) == 3:
        index = shape[2] // 2 if z_index is None else z_index
        z_unit = f" {length_unit}" if length_unit else ""
        title += f"\nXY slice at z{axis_suffix} = {coordinates[2][index]:g}{z_unit}"

    fig, ax = plt.subplots(layout="constrained")
    ax.set(title=title, xlabel=f"x{axis_suffix}{axis_unit}")
    if density.ndim == 1:
        ax.plot(coordinates[0], density, marker="." if shape[0] == 1 else None)
        ax.set_ylabel("Density")
    else:
        x, y = coordinates[:2]
        dx, dy = (1, 1)
        if boundaries:
            dx, dy = [(high - low) / size for (low, high), size in zip(boundaries[:2], shape[:2])]
        image = ax.imshow(
            np.ma.masked_invalid(density.T), origin="lower", cmap="magma",
            extent=(x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2),
        )
        ax.set_ylabel(f"y{axis_suffix}{axis_unit}")
        fig.colorbar(image, ax=ax, label="Density")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Run directory")
    parser.add_argument("--component", choices=LABELS, default="all", help="Density component (default: all)")
    parser.add_argument("--time", type=float, help="Choose the closest available time (default: latest)")
    parser.add_argument("--z-index", type=int, help="XY slice index for 3D snapshots (default: center)")
    parser.add_argument("--output", type=Path, help="Save to this image path")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    args = parser.parse_args(argv)
    if args.time is not None and not math.isfinite(args.time):
        parser.error("--time must be finite")
    if args.no_show:
        plt.switch_backend("Agg")

    def load_run(directory):
        nonlocal available, config
        frames = snapshot_frames(directory)
        if not frames:
            return False
        config_path = directory / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        available = snapshot_fields(frames, args.component, config)
        return bool(available)

    available, config = {}, {}
    try:
        directory, = runs([args.directory] if args.directory else [], load_run)
    except FileNotFoundError as exc:
        parser.error(str(exc).replace("matching output", f"an available {LABELS[args.component].lower()} snapshot"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    try:
        key = max(available)
        if args.time is not None:
            key = min(available, key=lambda frame: (abs(frame[0] - args.time), -frame[0], -frame[1]))
        density, shape = read_density(available[key], args.z_index)
        fig = plot_density(density, shape, args.component, key, config.get("simulation", {}), args.z_index)
        suffix = f"_step_{key[1]:08d}" if key[1] >= 0 else ""
        output = args.output or directory / f"density_{args.component}_t{key[0]}{suffix}.png"
        finish(fig, output, not args.no_show)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

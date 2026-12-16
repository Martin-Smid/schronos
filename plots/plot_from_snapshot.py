"""Plot a density snapshot from a Schronos run as a slice or a line-of-sight projection."""

import argparse
import json
from importlib.util import find_spec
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


def read_density(fields, z_index=None, *, volume=False):
    """Read a single plane unless a volume is needed for projection."""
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
        plane = data[:, :, z_index] if data.ndim == 3 and not volume else data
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


def yt_map(density, shape, simulation, z_index, project):
    """Sample a physical 3D grid with yt, returning x-first data in simulation units."""
    import yt
    from astropy import units as u

    yt.set_log_level("warning")
    units = simulation["sim_units"]
    length = u.Unit(units["dUnits"]).to("cm")
    mass = u.Unit(units["mUnits"]).to("g")
    bounds = np.array(simulation["boundaries"], dtype=float)
    dx = (bounds[:, 1] - bounds[:, 0]) / shape
    # SCHRONOS samples at lo + i*dx. yt expects the edges of cell-centred data.
    bounds -= dx[:, None] / 2
    if not project:
        # Keep the mmap slice cheap even for a very large cube.
        i = shape[2] // 2 if z_index is None else z_index
        bounds[2] = bounds[2, 0] + dx[2] * np.array([i, i + 1])
        density = density[:, :, None]
    field = ("gas", "density")
    ds = yt.load_uniform_grid(
        {"density": (density, "code_mass/code_length**3")},
        density.shape, bbox=bounds, length_unit=length, mass_unit=mass,
        periodicity=(False, False, False),
    )
    width = tuple((n * h, "code_length") for n, h in zip(shape[:2], dx[:2]))
    if project:
        plot = yt.ProjectionPlot(ds, "z", field, width=width, buff_size=shape[:2])
        unit = "code_mass/code_length**2"
    else:
        plot = yt.SlicePlot(ds, "z", field, width=width, buff_size=shape[:2])
        unit = "code_mass/code_length**3"
    return plot.frb[field].to_value(unit).T.copy()


def plot_density(density, shape, component, key, simulation, z_index=None, *, project=False, log=False, cmap='magma'):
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
    time_unit = units.get("tUnits", "")
    mass_unit = units.get("mUnits")
    label = "Surface density" if project else "Density"
    if length_unit and mass_unit and len(shape) == 3:
        power = 2 if project else 3
        if mass_unit == "Msun":
            mass_unit = r"$M_\odot$"
        label += f" [{mass_unit}/{length_unit}$^{{{power}}}$]"
    title = f"{LABELS[component]} at t = {time:g} {time_unit}".rstrip()
    if simulation.get("adaptive_cosmology"):
        title += " (comoving)"
    if step >= 0:
        title += f", step {step}"
    if project:
        title += "\nProjection along z"
    elif len(shape) == 3:
        index = shape[2] // 2 if z_index is None else z_index
        z_unit = f" {length_unit}" if length_unit else ""
        title += f"\nXY slice at z{axis_suffix} = {coordinates[2][index]:g}{z_unit}"

    fig, ax = plt.subplots(layout="constrained")
    ax.set(title=title, xlabel=f"x{axis_suffix}{axis_unit}")
    if density.ndim == 1:
        ax.plot(coordinates[0], density, marker="." if shape[0] == 1 else None)
        ax.set_ylabel(label)
        if log:
            ax.set_yscale("log")
    else:
        x, y = coordinates[:2]
        dx, dy = (1, 1)
        if boundaries:
            dx, dy = [(high - low) / size for (low, high), size in zip(boundaries[:2], shape[:2])]
        image = ax.imshow(
            np.ma.masked_invalid(density.T), origin="lower", cmap=cmap, norm="log" if log else "linear",
            extent=(x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2),
        )
        ax.set_ylabel(f"y{axis_suffix}{axis_unit}")
        fig.colorbar(image, ax=ax, label=label)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Run directory")
    parser.add_argument("--component", choices=LABELS, default="all", help="Density component (default: all)")
    parser.add_argument("--time", type=float, help="Choose the closest available time (default: latest)")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--projection", action="store_true", help="Integrate 3D density along z with yt")
    parser.add_argument("--log", action="store_true", help="Logarithmic density scale")
    parser.add_argument("--cmap", default="magma", help="Colormap for density maps")
    view.add_argument("--z-index", type=int, help="XY slice index for 3D snapshots (default: center)")
    parser.add_argument("--output", type=Path, help="Save to this image path")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    args = parser.parse_args(argv)
    if args.time is not None and not math.isfinite(args.time):
        parser.error("--time must be finite")
    if args.projection and find_spec("yt") is None:
        parser.error('Install yt with python -m pip install -e ".[plots]"')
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
        simulation = config.get("simulation", {})
        units = simulation.get("sim_units") or {}
        physical = (simulation.get("use_units") and simulation.get("boundaries")
                    and units.get("dUnits") and units.get("mUnits"))
        has_yt = find_spec("yt") is not None
        if args.projection and not physical:
            parser.error("--projection requires physical units and boundaries in run_config.json")
        density, shape = read_density(available[key], args.z_index, volume=args.projection)
        if args.projection and len(shape) != 3:
            parser.error("--projection requires a 3D snapshot")
        if len(shape) == 3 and physical and has_yt:
            density = yt_map(density, shape, simulation, args.z_index, args.projection)
        if args.log and not np.any(np.isfinite(density) & (density > 0)):
            parser.error("--log requires positive finite density")
        fig = plot_density(density, shape, args.component, key, simulation, args.z_index,
                           project=args.projection, log=args.log, cmap=args.cmap)
        suffix = f"_step_{key[1]:08d}" if key[1] >= 0 else ""
        prefix = "projection" if args.projection else "density"
        output = args.output or directory / f"{prefix}_{args.component}_t{key[0]}{suffix}.png"
        finish(fig, output, not args.no_show)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

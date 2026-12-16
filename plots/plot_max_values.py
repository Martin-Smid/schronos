"""Compare peak densities normalized to the first recorded step."""
import argparse

import numpy as np
import pandas as pd

if __package__:
    from ._common import finish, runs
else:
    from _common import finish, runs


def _has_maxima(directory):
    path = directory / "max_values.csv"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as stream:
        return any(line.strip() and not line.startswith(("#", ",")) for line in stream)


def plot_max_values(*directories, output=None, show=True):
    import matplotlib.pyplot as plt

    paths = runs(directories, _has_maxima)
    fig, ax = plt.subplots(figsize=(9, 5))
    for path in paths:
        data = pd.read_csv(path / "max_values.csv", comment="#", header=[0, 1], index_col=0)
        for (resolution, spin), values in data.items():
            if values.empty or not np.isfinite(values.iloc[0]) or values.iloc[0] <= 0:
                raise ValueError(f"{path}: normalization requires a positive initial maximum")
            ax.plot(data.index, (values / values.iloc[0]) ** 0.25, marker="o" if len(values) == 1 else None,
                    label=f"{path.name} ({resolution}, {spin})")
    ax.set(xlabel="Step", ylabel=r"$(\rho_{\max}/\rho_{\max,0})^{1/4}$")
    ax.legend()
    return finish(fig, output or paths[0] / "max_values.png", show)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*")
    parser.add_argument("--output")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    try:
        plot_max_values(*args.directories, output=args.output, show=not args.no_show)
    except (OSError, ValueError) as error:
        parser.error(f"max_values.csv: {error}")


if __name__ == "__main__":
    main()

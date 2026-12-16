"""Shared run selection and figure output for the standalone plotters."""
from pathlib import Path


def runs(paths, pattern):
    """Resolve explicit runs or select the latest matching simulation by timestamp."""
    roots = [Path("data"), Path("schronos_output")]
    project = Path(__file__).resolve().parents[1]
    if project != Path.cwd():
        roots.extend([project / "data", project / "schronos_output"])

    def matches(path):
        if callable(pattern):
            return pattern(path)
        return any(p.is_file() for p in path.glob(pattern))

    required = "matching output" if callable(pattern) else pattern
    if not paths:
        for root in roots:
            for path in sorted(root.glob("simulation_*"), reverse=True):
                if path.is_dir() and matches(path):
                    return [path]
        raise FileNotFoundError(f"No simulation_* with {required} in data/ or schronos_output/. Pass a run directory.")

    result = []
    for arg in paths:
        path = Path(arg).expanduser()
        if not path.exists() and path.parent == Path("."):
            path = next((root / path for root in roots if (root / path).is_dir()), path)
        if not path.is_dir() or not matches(path):
            raise FileNotFoundError(f"Expected a run directory containing {required}: {path}")
        result.append(path)
    return result


def finish(fig, output, show):
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Saved {output}")
    if show:
        plt.show()
    plt.close(fig)
    return output

# SCHRONOS

SCHRONOS is a GPU-accelerated Schrödinger–Poisson solver for ultralight dark matter in one, two or three dimensions. It couples wave fields to collisionless particles, gas and accreting sinks through gravity.

[Documentation](https://martin-smid.github.io/schronos/) · [Examples](examples/README.md) · [Validation](tests/README.md)

## Installation

You need an NVIDIA GPU, an NVIDIA driver, CUDA Toolkit 12.x and Python 3.11 or newer. See the [installation guide](https://martin-smid.github.io/schronos/installation.html) for setup and GPU checks.

```bash
git clone https://github.com/Martin-Smid/schronos.git
cd schronos
python3 -m venv venv
source venv/bin/activate
python -m pip install -e ".[cuda12,test]"
```

On Windows, use `py -m venv venv` and activate with `.\venv\Scripts\Activate.ps1` in PowerShell or `venv\Scripts\activate.bat` in Command Prompt.

## Quick start

Save this as `quickstart.py` in the repository root. It evolves a single soliton for 10 Myr in a 20 kpc box on a 32 × 32 × 32 grid.

```python
from importlib.resources import files
from schronos import Simulation_Class, Wave_vector_class

profile = files("schronos").joinpath("solitons", "GroundState(1).dat")

sim = Simulation_Class(
    dim=3,
    boundaries=[(-10, 10)] * 3,
    N=32,
    total_time=0.01,
    h=0.001,
    save_max_vals=True,
)
soliton = Wave_vector_class(
    simulation=sim,
    packet_type=str(profile),
    means=[0, 0, 0],
    st_deviations=[0.5] * 3,
    momenta=[0, 0, 0],
    mass=1,
    omega=1,
    spin=0,
    desired_soliton_mass=53_090_064.0,
    random_seed=42,
)
sim.add_wave_vector(soliton)
sim.evolve(save_every=5)
print(sim.snapshot_directory)
```

Run the simulation and plot the central slice of the final density snapshot:

```bash
python quickstart.py
python plots/plot_from_snapshot.py --no-show
```

The simulation prints its output directory under `schronos_output/`. The plotter prints the path to the saved PNG.

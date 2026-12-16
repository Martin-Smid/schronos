# Rotation curves

Rotation curves show the mass-weighted mean azimuthal streaming velocity and its
standard deviation in cylindrical radial bins. They measure the motion of the
component. Circular speed inferred from the gravitational field is a separate quantity.

## Saving rotation curves

In a 3D simulation, add gas or N-body particles with `sim.add_baryons` and run
`sim.evolve(save_every=SAVE_EVERY)`. Fixed-step evolution
writes curves automatically at the snapshot cadence for each supported component.
The saved curves use 40 bins and select gas cells within 1 length unit and
particles within 2 length units of the plane perpendicular to the rotation axis.
The adaptive cosmology loop skips rotation diagnostics.

`rotational_velocity.dat` is comma-separated with columns `time`, `component`,
`R` (bin-center radius), `vphi_mean`, `vphi_std`, and `weight` (mass in the bin).
Empty bins have zero weight and `nan` velocities. `rotation_frames.csv` records the
center, bulk velocity, axis, radial and height cuts, enclosed mass fraction, axis
coherence, status, and units for each component and saved time. Check `status`
when a curve is missing, for example when the periodic center is ambiguous or the
net angular momentum cannot define an axis.

## Frame and radial cutoff

The shared GPU calculation in `Rotation_Curve_Class.py` uses particle masses for
N-body data and cell masses (`rho*dV`) for gas. Each component has its own frame.
A circular mean locates the periodic image used to calculate the center of mass.
This procedure assumes a single localized component. The routine uses nearest
periodic displacements, subtracts the bulk velocity, and takes the net angular
momentum direction as the axis. Axis coherence is the magnitude of the net angular
momentum divided by the sum of the individual angular momentum magnitudes.

The default radial cutoff is the cylindrical half-mass radius before the height
cut, bounded by half the shortest box side and by `rmax` if supplied.
`enclosed_mass_fraction` records the actual fraction inside the resulting radius
before the height cut. Ties at the boundary can increase that fraction, while
radial caps can reduce it. Set `mass_fraction=None` to use only the radial caps,
or set a fraction in `(0, 1]`.

The component method returns four NumPy arrays. Its height cut defaults to
`zmax=None`. Supply a common axis when comparing signed rotation across components
or times.

```python
R, mean, sigma, weight = baryons.compute_rotation_curve(
    center=(0, 0, 0), axis=(0, 0, 1), mass_fraction=None, rmax=8, zmax=2,
)
```

## Convenient plotting entry point

Set `run` to the simulation output directory. This example plots the latest time
with usable bins and writes `rotation_curves.png` in that directory. The plotted
values preserve the units recorded in `rotation_frames.csv`. Shading shows one
standard deviation around the mean.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

run = Path("schronos_output/simulation_...")
rows = np.genfromtxt(
    run / "rotational_velocity.dat", delimiter=",", names=True,
    dtype=None, encoding="utf-8", ndmin=1,
)
rows = rows[
    (rows["weight"] > 0) & np.isfinite(rows["vphi_mean"]) & np.isfinite(rows["vphi_std"])
]
if not rows.size:
    raise ValueError("No usable rotation bins. Check rotation_frames.csv for frame status.")

time = rows["time"].max()
latest = rows[rows["time"] == time]
fig, ax = plt.subplots()
for component in np.unique(latest["component"]):
    curve = np.sort(latest[latest["component"] == component], order="R")
    radius, mean, sigma = curve["R"], curve["vphi_mean"], curve["vphi_std"]
    line, = ax.plot(radius, mean, marker=".", label=component)
    ax.fill_between(radius, mean - sigma, mean + sigma, color=line.get_color(), alpha=0.2)
ax.set(xlabel="Cylindrical radius", ylabel="Mean azimuthal velocity", title=f"t = {time:g}")
ax.legend()
fig.savefig(run / "rotation_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
```

"""Shared helpers of the gas hydrodynamics validation tests (test_gas_hydro_*.py): a stand-alone periodic gas box
without gravity, the same set-up as tests/gas/test_gas_sod_shock_tube.py but for any dim. Not a test itself."""

from pathlib import Path
import io
import sys
from contextlib import redirect_stdout

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class

RESULTS_DIR = Path(__file__).resolve().parent / "results"  # git-ignored


def cell_centres(dim, n, length=1.0):
    """Cell-centre coordinates (x, y, ...) of the unit periodic box, each of shape (n,)*dim ('ij' indexing)."""
    dx = length / n
    idx = np.indices((n,) * dim, dtype=np.float64)
    return [(i + 0.5) * dx for i in idx]


def make_gas(dim, n, rho, pressure, vel=None, gamma=1.4, cfl=0.4, length=1.0, **numerics):
    """Stand-alone Fluid on [0, length)^dim with N = n cells per side; rho, pressure, vel[i] are numpy arrays of
    shape (n,)*dim (vel = None: at rest). Total energy E = P / (gamma - 1) + rho v^2 / 2.
    numerics: optional Fluid keyword arguments (riemann_solver, sweep_order, ...); none = the class defaults."""
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(0.0, length)] * dim, N=n, total_time=1.0, h=1e-3,
                               order_of_evolution=2, use_gravity=False, static_potential=None,
                               save_max_vals=False, m_s=2.5e-22, use_sponge=False, self_int=False, use_units=False)
    shape = (n,) * dim
    vel = [np.zeros(shape) for _ in range(dim)] if vel is None else vel
    v = [np.asarray(c, dtype=np.float64) for c in vel] + [np.zeros(shape)] * (3 - dim)
    gas = Fluid(simulation=sim, rho=rho, vx=v[0], vy=v[1], vz=v[2], cs=1.0, gamma=gamma, cfl=cfl,
                   name="hydro_test", rho_floor=1e-12, e_floor=1e-12, max_substeps=10 ** 6, **numerics)
    v2 = sum(c * c for c in vel)
    gas.E = cp.asarray(np.asarray(pressure) / (gamma - 1.0) + 0.5 * np.asarray(rho) * v2)
    return gas


def advance(gas, t_end, t=0.0, callback=None):
    """Advance the gas with CFL steps (one substep per drift call, no force) up to time t_end; returns (t, steps).
    callback(t) is called after every step."""
    no_force = (0.0, 0.0, 0.0)
    steps = 0
    while t < t_end - 1e-14:
        dt = min(gas._compute_cfl_timestep(), t_end - t)
        gas.drift(dt, no_force)
        t += dt
        steps += 1
        if callback is not None:
            callback(t)
    return t, steps


def totals(gas):
    """Mass, momentum vector and total energy of the gas (sums over cells times the cell volume)."""
    dv = gas.cell_volume
    mass = float(cp.sum(gas.rho)) * dv
    mom = np.array([float(cp.sum(gas.rho * v)) * dv for v in gas.vel])
    energy = float(cp.sum(gas.E)) * dv
    return mass, mom, energy


def pressure(gas):
    return cp.asnumpy(gas._compute_pressure(gas.rho, gas.E))


def save_figure(fig, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path

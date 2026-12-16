"""Shared helpers of the test_selfint_*.py tests: a small use_units=False simulation (hbt = m = c = 1) with chosen psi."""
import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cupy as cp
import numpy as np
import pandas as pd

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def make_sim(psis, L, h, steps, order=2, dim=1, **self_int):
    """Simulation without gravity on [-L/2, L/2)^dim, N = psis[0].shape[0]; wave function i starts as psis[i] (numpy or cupy).
    self_int: self_int_model=..., self_int_g=..., ... Returns (sim, output_root)."""
    N = psis[0].shape[0]
    root = tempfile.mkdtemp(prefix="selfint_test_")
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(-L / 2, L / 2)] * dim, N=N, total_time=steps * h, h=h, order_of_evolution=order,
                               use_gravity=False, use_units=False, use_sponge=False, output_root=root, **self_int)
        sim.strict_time_step = False
        assert len(psis) % 2 == 1, "the components come from a Wave_vector_class of spin (n - 1) / 2: use an odd number"
        container = Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0] * dim, st_deviations=[1.0] * dim,
                                      momenta=[0] * dim, mass=1, omega=1, spin=(len(psis) - 1) // 2, desired_soliton_mass=1.0)
        for wave in container.wave_vector:
            wave.spherical_spin_basis = False         # the amplitudes are replaced below by Cartesian components (i-SPin needs them)
        sim.add_wave_vector(container)
        sim.initialize_simulation()
    for wf, psi in zip(sim.wave_functions, psis):
        wf.psi = cp.asarray(psi, dtype=cp.complex128)
    return sim, root


def run(sim, root, diagnostics_every=1):
    """Evolve and return (final psi list as numpy, energy DataFrame); removes the output folder."""
    with contextlib.redirect_stdout(io.StringIO()):
        sim.evolve(save_every=10 ** 9, diagnostics_every=diagnostics_every)
    energy = pd.read_csv(Path(sim.snapshot_directory) / "energy.csv")
    psis = [cp.asnumpy(wf.psi) for wf in sim.wave_functions]
    shutil.rmtree(root, ignore_errors=True)
    return psis, energy


def grid(N, L):
    return np.linspace(-L / 2, L / 2, N, endpoint=False)

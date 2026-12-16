"""Check: static_potential acts on particles, sinks and gas (not only on psi) and is stored in checkpoints.

The potential is V = Vp * sum_i (1 - cos(2 pi x_i / L)) (a periodic harmonic well, V = 1/2 k r^2 near the centre with
k = omega^2, omega = 2 pi / 0.5 Gyr; a plain quadratic is not periodic and its FFT gradient rings at the box edge). Gravity is off.
Half an oscillation period (0.25 Gyr) is integrated, a body that starts at x0 at rest must arrive at -x0.
    1) one test particle (Baryons): position vs x0 cos(omega t), K + W (with W_static) is conserved,
    2) one sink (SinkNBody): the same,
    3) gas: the centre of mass of a cloud oscillates as x0 cos(omega t),
    4) round trip: a run with static_potential, from_checkpoint WITHOUT the function and resume end bitwise equal to the
       uninterrupted run (the evaluated potential is stored as static_potential.npy)."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

L = 10.0
N_GRID = 32
H = 2.0e-3
STEPS = 125                         # 0.25 Gyr = half a period
OMEGA = 2 * np.pi / 0.5
X0 = 1.0                            # start offset [kpc]
MAX_POSITION_ERROR = 0.05           # of x0 (the cos well is not exactly harmonic: ~1 % at this amplitude)
MAX_GAS_POSITION_ERROR = 0.10       # default gas scheme (HLLC + RK2 + van Leer): measured 6.5 % on an A100; the cloud (sigma = 1.6 cells) is barely resolved.
                                    # Old scheme (rusanov, euler, minmod, fixed): 4.6 %, kept at MAX_POSITION_ERROR below.
MAX_ENERGY_DRIFT = 5.0e-2           # relative variation of E_tot_cons (W_static of a CIC-deposited particle is cell-smoothed: ~2 %)


def well(sim):
    x, y, z = sim.grids
    vp = OMEGA ** 2 * L ** 2 / (4 * np.pi ** 2)
    return vp * sum(1.0 - cp.cos(2 * np.pi * g / L) for g in (x, y, z))


def make_sim(root, static=well, steps=STEPS):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N_GRID, total_time=steps * H, h=H,
                                use_gravity=False, use_sponge=False, static_potential=static, output_root=root)


def particle(sim):
    body = Baryons(simulation=sim, N_particles=1, total_mass=1.0, init_profile="uniform")
    body.positions = cp.asarray([[X0, 0.0, 0.0]])
    body.velocities = cp.zeros((1, 3))
    body.invalidate_density_cache()
    return body


def sink(sim):
    return SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0], initial_positions=[[X0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]])


def gas(sim):
    x, y, z = (cp.asnumpy(g) for g in sim.grids)
    rho = np.exp(-0.5 * ((x - X0) ** 2 + y ** 2 + z ** 2) / 0.5 ** 2) + 1.0e-12
    rho *= 1.0e5 / (rho.sum() * sim.dV)
    zeros = np.zeros_like(rho)
    return Fluid(simulation=sim, rho=rho, vx=zeros, vy=zeros, vz=zeros, cs=0.05, gamma=5.0 / 3.0, tcool=None,
                    e_floor=1.0e-10, rho_floor=1.0e-12, cfl=0.4, max_substeps=60, name="cloud")  # 60: the less diffusive default scheme (HLLC + RK2, van Leer) needs 31 substeps of the 0.25 Gyr step on an A100; the old scheme needed fewer than 20


def run(sim, body):
    """Evolve baryons only; returns the energy log."""
    sim.add_baryons(body)
    with redirect_stdout(io.StringIO()):
        sim.initialize_simulation()
        sim.evolution.evolve([], save_every=STEPS, diagnostics_every=5)
    return pd.read_csv(Path(sim.evolution.scribe.snapshot_directory) / "energy.csv")


def check_energy(log, name):
    drift = (log.E_tot_cons - log.E_tot_cons.iloc[0]).abs().max() / abs(log.E_tot_cons).max()
    print(f"{name}: relative variation of E_tot_cons {drift:.2e}")
    assert drift < MAX_ENERGY_DRIFT, f"{name}: K + W is not conserved ({drift:.2e})"


def main():
    tmp = tempfile.mkdtemp(prefix="static_potential_test_")
    try:
        sim = make_sim(tmp)
        body = particle(sim)
        log = run(sim, body)
        x_end = float(body.positions[0, 0])
        print(f"particle: x(0.25 Gyr) = {x_end:.4f} (expected {-X0})")
        assert abs(x_end + X0) < MAX_POSITION_ERROR * X0, "the particle does not feel static_potential"
        check_energy(log, "particle")

        sim = make_sim(tmp)
        body = sink(sim)
        log = run(sim, body)
        x_end = float(body.positions[0, 0])
        print(f"sink: x(0.25 Gyr) = {x_end:.4f} (expected {-X0})")
        assert abs(x_end + X0) < MAX_POSITION_ERROR * X0, "the sink does not feel static_potential"
        check_energy(log, "sink")

        sim = make_sim(tmp)
        body = gas(sim)
        run(sim, body)
        x = cp.asarray(sim.grids[0])
        com = float(cp.sum(body.rho * x) / cp.sum(body.rho))
        print(f"gas: centre of mass x(0.25 Gyr) = {com:.4f} (expected {-X0})")
        assert abs(com + X0) < MAX_GAS_POSITION_ERROR * X0, "the gas does not feel static_potential"

        # the old numerics (still selectable) must keep the original 5 % accuracy
        saved = (Fluid.sweep_order, Fluid.riemann_solver, Fluid.time_integrator, Fluid.limiter)
        Fluid.sweep_order, Fluid.riemann_solver, Fluid.time_integrator, Fluid.limiter = "fixed", "rusanov", "euler", "minmod"
        try:
            sim = make_sim(tmp)
            body = gas(sim)
            run(sim, body)
            com_old = float(cp.sum(body.rho * x) / cp.sum(body.rho))
        finally:
            Fluid.sweep_order, Fluid.riemann_solver, Fluid.time_integrator, Fluid.limiter = saved
        print(f"gas, old numerics: centre of mass x(0.25 Gyr) = {com_old:.4f} (expected {-X0})")
        assert abs(com_old + X0) < MAX_POSITION_ERROR * X0, "the gas (old numerics) does not feel static_potential"

        # round trip: uninterrupted run vs from_checkpoint without the function + resume
        sim = make_sim(tmp)
        body = particle(sim)
        sim.add_baryons(body)
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=25, diagnostics_every=25)
        reference = cp.asnumpy(body.positions).copy()
        run_folder = Path(sim.snapshot_directory)
        middle = run_folder / "checkpoints" / "step_00000050"
        with redirect_stdout(io.StringIO()):
            resumed = Simulation_Class.from_checkpoint(str(middle))      # no static_potential passed
            resumed.resume()
        assert resumed.static_potential is not None
        after = cp.asnumpy(resumed.baryonic_matter[0].positions)
        assert np.array_equal(reference, after), f"resume differs: {reference} vs {after}"
        print("PASS: static_potential acts on particles, sinks and gas, is stored in checkpoints (resume is bitwise equal)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

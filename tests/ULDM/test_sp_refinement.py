"""Separate SP time self-convergence from spatial refinement, with fixed physical data."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos import Simulation_Class, Wave_vector_class


def initial(n):
    x = 2*np.pi*np.arange(n)/n
    return 0.1 * (1 + 0.2*np.cos(x) + 0.08j*np.sin(2*x))


def solve(order, n, steps, start=None):
    with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sim = Simulation_Class(
            dim=1,
            boundaries=[(0, 2*np.pi)],
            N=n,
            h=1.6/steps,
            total_time=1.6,
            order_of_evolution=order,
            use_gravity=True,
            use_units=False,
            use_sponge=False,
            output_root=root,
        )
        # Deliberate fixed-step operator study, including coarse steps.
        sim.strict_time_step = False
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim,
            packet_type="gaussian",
            means=[0],
            st_deviations=[1.],
            momenta=[0],
            mass=1,
            omega=1,
            spin=0,
        ))
        sim.initialize_simulation()
        w = sim.wave_functions[0]
        w.psi = cp.asarray(initial(n) if start is None else start, dtype=cp.complex128)
        sim.evolve(save_every=steps, diagnostics_every=steps)
        return cp.asnumpy(w.psi)


def errors(a, b):
    return np.array([np.linalg.norm(x-y)/np.linalg.norm(y)
                     for x,y in [(a,b), (abs(a)**2, abs(b)**2)]])


def main():
    for order in (2, 4, 6):
        n = 12
        steps = (5, 10, 20, 40)
        waves = [solve(order, n, count) for count in steps]
        repeat = solve(order, n, steps[-1])
        reverse = solve(order, n, steps[-1], repeat.conj()).conj()
        floor = np.maximum(errors(repeat, waves[-1]), errors(reverse, initial(n)))
        delta = np.array([errors(a,b) for a,b in zip(waves,waves[1:])])
        p = np.log2(delta[:-1]/delta[1:])
        print(order, "psi and density", p, "differences", delta, "floor", floor)
        if np.any(delta <= 20 * np.maximum(floor, np.finfo(float).eps)):
            raise AssertionError("INCONCLUSIVE: time differences too close to roundoff")
        np.testing.assert_allclose(p, order, rtol=0, atol=0.3)
        assert np.max(abs(p[0]-p[1])) < 0.15, "outside asymptotic range"
    grids = (6, 12, 24)
    coarse = [solve(6, n, 64) for n in grids]
    fine = [solve(6, n, 128) for n in grids]
    spatial = np.array([errors(a, b[::2]) for a,b in zip(fine, fine[1:])])
    temporal = np.array([errors(a,b) for a,b in zip(coarse,fine)])
    print("spatial", spatial, "temporal", temporal)
    # Compare both temporal changes on each common mesh. No fitted power
    # law is claimed for a spectral method.
    for i, diff in enumerate(spatial):
        uncertainty = temporal[i] + errors(coarse[i+1][::2], fine[i+1][::2])
        assert np.all(uncertainty < diff / 10), "time error contaminates N scan"
    assert np.all(spatial[1] < spatial[0] / 4), "less than second-order improvement"
    print("PASS: fixed-grid time order and fixed-IC spatial refinement")
    return True


if __name__ == "__main__":
    main()

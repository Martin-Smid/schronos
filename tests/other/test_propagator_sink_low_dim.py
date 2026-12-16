"""Check: the analytic sink potential does not crash for dim < 3 (B2).

Evolution_Class._compute_sink_potential_analytic_kspace unpacked k_space into kx, ky, kz and read boundaries[2], so any
system whose class name starts with "sink" raised for dim = 1 or 2. A stand-in sink system is enough here (no evolution).
The potential must be finite, attractive and have zero mean for dim = 1, 2 and 3 (dim = 3 is also covered bitwise by the benchmarks).
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Evolution_Class import Evolution_Class
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class


class SinkStandIn:
    def __init__(self, dim, position):
        self.mass_bh = cp.asarray([1.0e3])
        self.mass_res = cp.asarray([0.0])
        self.positions = cp.asarray([list(position) + [0.0] * (3 - dim)])
        self.softening_bh = 0.5


def sink_potential(dim, N=16):
    sim = Simulation_Class(dim=dim, boundaries=[(-5.0, 5.0)] * dim, N=N, total_time=0.01, h=1e-3)
    prop = Propagator_Class(sim)
    sim.baryonic_matter = [SinkStandIn(dim, [0.0] * dim)]
    evolution = Evolution_Class.__new__(Evolution_Class)          # only the attributes the method reads
    evolution.simulation, evolution.propagator = sim, prop
    evolution._sink_k_cache, evolution._sink_soft_cache = None, {}
    return evolution._compute_sink_potential_analytic_kspace()


def main():
    for dim in (1, 2, 3):
        phi = sink_potential(dim)
        assert phi.shape == (16,) * dim and phi.dtype == cp.float64
        assert bool(cp.isfinite(phi).all())
        assert abs(float(phi.mean())) < 1e-9 * float(cp.abs(phi).max()), "zero mode must be removed"
        assert float(phi.min()) < 0.0, "attractive potential: minimum below zero"
        print(f"  dim {dim}: finite, zero mean, minimum {float(phi.min()):.3e}")
    print("PASS: the analytic sink potential works for dim 1, 2 and 3")


if __name__ == "__main__":
    main()

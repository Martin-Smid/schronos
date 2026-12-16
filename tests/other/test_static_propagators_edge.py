"""Check: static propagators with the edge factor 0.5 are built only for order 2 (A4).

The half kick of the first and last step exists only in order 2 (orders 4 and 6 pass no edge flags), so for them only the
edge factor 1.0 is needed: 2 / 3 / 4 arrays for order 2 / 4 / 6 (were 2 / 6 / 8 with 0.5 keys). The check that the kicks of
orders 4 and 6 never look up a (label, 0.5) key is made by running a few steps with a recording dictionary.
"""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

EXPECTED = {2: {("full", 1.0), ("full", 0.5)},
            4: {("v0", 1.0), ("v1", 1.0), ("v2", 1.0)},
            6: {("t1", 1.0), ("t2", 1.0), ("t3", 1.0), ("t4", 1.0)}}


class RecordingDict(dict):
    def __init__(self, *args):
        super().__init__(*args)
        self.queried = set()

    def __contains__(self, key):
        self.queried.add(key)
        return super().__contains__(key)


def static(sim):
    return -1.0e-3 * (sim.grids[0] ** 2 + sim.grids[1] ** 2 + sim.grids[2] ** 2)


def build(root, order):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-6.0, 6.0)] * 3, N=16, total_time=0.004, h=1e-3, use_sponge=False,
                               order_of_evolution=order, static_potential=static, output_root=root)
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0], st_deviations=[0.5] * 3,
            momenta=[0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7))
        sim.initialize_simulation()
    return sim


def main():
    tmp = tempfile.mkdtemp(prefix="static_edge_test_")
    try:
        for order, keys in EXPECTED.items():
            sim = build(tmp, order)
            stored = set(sim.evolution.static_propagators)
            assert stored == keys, f"order {order}: keys {sorted(stored)} instead of {sorted(keys)}"
            sim.evolution.static_propagators = RecordingDict(sim.evolution.static_propagators)
            with redirect_stdout(io.StringIO()):
                sim.evolve(save_every=sim.num_steps, diagnostics_every=sim.num_steps)
            queried = sim.evolution.static_propagators.queried
            assert queried and queried <= keys, f"order {order}: the kick looked up {sorted(queried - keys)}, which is not stored"
            print(f"  order {order}: {len(stored)} static propagators, all {len(queried)} looked-up keys exist")
        print("PASS: static propagators with edge factor 0.5 exist only for order 2")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

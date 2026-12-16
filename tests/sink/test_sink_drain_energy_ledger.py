"""Test: moving mass from the reservoir to the BH (drain_reservoir) is booked in the energy ledger.

Both components are Gaussians of different widths (softening_cusp for the reservoir, softening_bh for the BH), so the
sink-sink potential energy W of Diagnostics changes when mass moves between them. The change is booked in E_diss_kin_total
with the sign of the other events (E_diss += energy before - energy after), so that K + W + E_diss does not jump.
a) isolated sinks, softening_cusp != softening_bh: the jump of E_tot_cons = K + W + U_iso + E_diss at a drain is below 1e-9 of |W|
   (before the change it was of the order of |W|).
b) equal softenings: nothing is booked (E_diss_kin_total unchanged) and E_tot_cons does not move.
c) merging keeps its exact bookkeeping with different softenings (regression guard, jump < 1e-9 of the energy lost)."""

from pathlib import Path
import contextlib
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 10.0


def build(positions, velocities, eps_bh, eps_cusp):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=32, total_time=0.01, h=1.0e-3, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
        sink = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[5.0e10, 5.0e10], initial_positions=positions,
                         initial_velocities=velocities, softening_bh=eps_bh, softening_cusp=eps_cusp, smooth_force=True)
        sink.mass_res = cp.asarray([3.0e10, 3.0e10])
        sink.mass_bh = cp.asarray([2.0e10, 2.0e10])
        sink.masses = sink.mass_bh + sink.mass_res
        sink.reservoir_tau = 0.0                                 # drain all of it
        sim.add_baryons(sink)
        sim.initialize_simulation()
    return sim, sink


def conserved(sim):
    evolution = sim.evolution
    v = evolution.diagnostics.compute_energy(sim.wave_functions, evolution._compute_total_density(sim.wave_functions), 0.0)
    return v["K_total"] + v["W"] + v["U_iso"] + v["E_diss"], abs(v["W"])


def check_drain():
    for eps_bh, eps_cusp, label in ((0.3, 1.0, "a"), (0.1, 1.0, "a"), (0.3, 0.3, "b")):
        sim, sink = build([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]], [[0.0, -20.0, 0.0], [0.0, 20.0, 0.0]], eps_bh, eps_cusp)
        e0, w = conserved(sim)
        booked0 = float(sink.E_diss_kin_total)
        moved = sink.drain_reservoir(1.0e-3, report_transfer=True)
        e1, _ = conserved(sim)
        jump = abs(e1 - e0) / w
        print(f"{label}) drain eps_bh {eps_bh}, eps_cusp {eps_cusp}: moved {moved:.3e} Msun, E_tot_cons jump / |W| = {jump:.2e}, "
              f"booked {float(sink.E_diss_kin_total) - booked0:+.4e}")
        assert moved > 0.0
        assert jump < 1.0e-9, "drain_reservoir leaves its gravitational energy change out of E_diss"
        if eps_bh == eps_cusp:
            assert float(sink.E_diss_kin_total) == booked0, "nothing may be booked when the two widths are equal"


def check_merge():
    sim, sink = build([[-0.5, 0.1, 0.0], [0.5, -0.1, 0.0]], [[0.0, -5.0, 0.0], [0.0, 5.0, 0.0]], 0.3, 1.0)
    e0, _ = conserved(sim)
    n, lost = sink.merge_close_sinks(r_merge=2.0)
    e1, _ = conserved(sim)
    print(f"c) merge with different softenings: merged {n}, lost {lost:.3e}, E_tot_cons jump / lost = {abs(e1 - e0) / lost:.1e}")
    assert n == 1 and abs(e1 - e0) < 1.0e-9 * lost


def main():
    check_drain()
    check_merge()
    print("PASS: reservoir drain and merge keep K + W + E_diss continuous")


if __name__ == "__main__":
    main()

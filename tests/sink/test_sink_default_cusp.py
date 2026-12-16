"""Test: the default width of the sink reservoir Gaussian (softening_cusp) equals the BH width (softening_bh).

With different widths every drain_reservoir transfer changes the sink-sink potential energy W (measured in tests/sink/tb_uldm_hui_energy.py:
of order 0.01-0.5 dM Phi0 per moved mass for the old default cusp = capture_radius). With equal widths the change is exactly zero.
a) default constructor arguments: softening_cusp == softening_bh (also when softening_bh / softening_length are given), capture_radius
   keeps its own default and does not influence the cusp
b) default arguments: a drain books nothing (E_diss_kin_total unchanged) and W does not change
c) an explicit, different softening_cusp is respected and still books a nonzero amount (the old behaviour stays reachable)
d) checkpoint: an explicit cusp survives, and a checkpoint written with the old default (cusp = capture_radius) loads with ITS value"""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 10.0
H = 1.0e-3


def build(tmp=None, steps=1, **kwargs):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=16, total_time=steps * H, h=H, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, **({} if tmp is None else {"output_root": tmp}))
        sink = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[5.0e10, 5.0e10],
                         initial_positions=[[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                         initial_velocities=[[0.0, -20.0, 0.0], [0.0, 20.0, 0.0]], smooth_force=True, **kwargs)
        sink.mass_res = cp.asarray([3.0e10, 3.0e10])
        sink.mass_bh = cp.asarray([2.0e10, 2.0e10])
        sink.masses = sink.mass_bh + sink.mass_res
        sink.reservoir_tau = 0.0
        sim.add_baryons(sink)
        sim.initialize_simulation()
    return sim, sink


def drain(sink):
    booked0 = float(sink.E_diss_kin_total)
    w0 = float(sink.potential_energy_analytic())
    moved = sink.drain_reservoir(1.0e-3, report_transfer=True)
    assert moved > 0.0
    return float(sink.E_diss_kin_total) - booked0, float(sink.potential_energy_analytic()) - w0, abs(w0)


def sink_of(sim):
    return next(b for b in sim.baryonic_matter if isinstance(b, SinkNBody))


def main():
    # a) defaults
    sim, sink = build()
    assert sink.softening_cusp == sink.softening_bh, (sink.softening_cusp, sink.softening_bh)
    assert sink.capture_radius == 2.5 * min(sim.dx) and sink.softening_cusp != sink.capture_radius
    _, sink2 = build(softening_bh=0.7)
    assert sink2.softening_cusp == 0.7
    _, sink3 = build(softening_length=0.9, capture_radius=2.0)
    assert sink3.softening_bh == 0.9 and sink3.softening_cusp == 0.9 and sink3.capture_radius == 2.0
    print(f"a) default cusp == softening_bh == {sink.softening_bh:.4g} (capture_radius {sink.capture_radius:.4g} unchanged)")

    # b) default drain books nothing
    booked, dw, w = drain(sink)
    print(f"b) default drain: booked {booked:+.3e}, dW/|W| = {dw / w:.2e}")
    assert booked == 0.0 and abs(dw) < 1.0e-12 * w

    # c) explicit different cusp is respected and books energy
    _, sink4 = build(softening_cusp=1.0)
    assert sink4.softening_cusp == 1.0 and sink4.softening_bh != 1.0
    booked, dw, w = drain(sink4)
    print(f"c) explicit cusp 1.0: booked {booked:+.3e}, dW/|W| = {dw / w:.2e}")
    assert booked != 0.0 and abs(booked) > 1.0e-6 * w and abs(booked + dw) < 1.0e-9 * w

    # d) checkpoint round trip, explicit value and a file written with the old default
    tmp = tempfile.mkdtemp(prefix="sink_cusp_")
    try:
        sim, sink = build(tmp, steps=2, softening_cusp=0.8)
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=2, diagnostics_every=2)
        run_dir = Path(sim.snapshot_directory)
        with redirect_stdout(io.StringIO()):
            loaded = sink_of(Simulation_Class.from_checkpoint(str(run_dir)))
        assert loaded.softening_cusp == 0.8 and loaded.softening_bh == sink.softening_bh
        old_value = sink.capture_radius                       # what the old default would have been
        for manifest_path in (run_dir / "checkpoints").glob("step_*/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for component in manifest["components"]:
                component["metadata"]["softening_cusp"] = old_value
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            legacy = sink_of(Simulation_Class.from_checkpoint(str(run_dir)))
        assert legacy.softening_cusp == old_value != legacy.softening_bh
        print(f"d) checkpoint keeps explicit cusp 0.8 and a file written with the old default ({old_value:.4g}) loads with that value")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: default softening_cusp == softening_bh")


if __name__ == "__main__":
    main()

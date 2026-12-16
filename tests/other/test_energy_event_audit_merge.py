"""Test: formation followed immediately by a merger writes TWO audit rows (formation, then merging_after_formation), with a snapshot
taken in between (Evolution._check_and_form_sinks, sim.audit_energy_events).

Setup
    Two clumps of three cold particles at (+-1.5, 0, 0) kpc, 3 kpc apart (more than the aggregation radius of 2 cells = 1.25 kpc, so
    they form two sinks) with merge_r_cells = 8 (5 kpc), merge_interval = 1: the two new sinks are bound and merge right after the
    formation. _check_and_form_sinks is called once, directly.

Checks
    1 the call forms two sinks and merges them into one
    2 energy_events.csv has the rows "formation" then "merging_after_formation" (consecutive order numbers, same step); the formation
      row removes all particles, the merging row has no particle change and a nonzero ledger entry dL_merge
    3 the two rows add up to the pre/post change of the whole call, measured independently (two snapshots around the call): the
      mechanical energy, the ledger and every column of both
    4 the merging row alone is not the combined change (the intermediate snapshot separates the two operations)
    5 audit off: no file, same result (one sink of the same mass)
    6 with a static potential the rows still add up to the change that the MAIN diagnostic (compute_energy: K + W + U_iso + E_diss, W
      including the static term) sees across the call, and the static term is its own column (dW_static, nonzero at the formation)
    7 resumed audit: an existing energy_events.csv with an OLD header (26 columns, no dW_static) is left untouched and the rows go to a
      new file energy_events_2.csv with the current header (no shifted columns); further rows append to that new file"""

from pathlib import Path
import contextlib
import csv
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class

BOX, N_GRID = 10.0, 32
POSITIONS = [[1.5, 0.0, 0.0], [1.6, 0.1, 0.0], [1.5, 0.1, 0.1], [-1.5, 0.0, 0.0], [-1.6, 0.1, 0.0], [-1.5, 0.1, 0.1]]
MASS_EACH = 6.0e8
TOLERANCE = 1.0e-9
MECH = ("K_sink", "K_nonsink_baryons", "K_waves", "W_grid_self", "W_sink_self", "W_cross", "W_static", "U_iso")
LEDGER = ("L_form", "L_kin", "L_merge", "L_uldm", "L_sponge")
COLUMNS = {"dK_sink": "K_sink", "dK_nonsink_baryons": "K_nonsink_baryons", "dK_waves": "K_waves", "dW_grid_self": "W_grid_self",
           "dW_sink_self": "W_sink_self", "dW_cross": "W_cross", "dW_static": "W_static", "dU_iso": "U_iso", "dL_form": "L_form", "dL_kin": "L_kin",
           "dL_merge": "L_merge", "dL_uldm": "L_uldm", "dL_sponge": "L_sponge", "dM_bh": "M_bh", "dM_res": "M_res", "dM_particles": "M_particles"}


def static_well(sim):
    x, y, z = sim.grids
    return 5.0 * (x ** 2 + y ** 2 + z ** 2)


def build(audit, tmp, static=None):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N_GRID, total_time=0.1, h=1.0e-3, order_of_evolution=2, use_gravity=True,
                               use_units=True, use_sponge=False, self_int=False, output_root=tmp, static_potential=static,
                               sink_formation=dict(density_threshold=1.0, consecutive_steps=1, check_interval=1, merge_r_cells=8, merge_interval=1))
        particles = Baryons(sim, N_particles=len(POSITIONS), total_mass=MASS_EACH * len(POSITIONS), init_profile="uniform")
        particles.positions = cp.asarray(POSITIONS, dtype=cp.float64)
        particles.velocities = cp.zeros((len(POSITIONS), 3), dtype=cp.float64)
        sim.add_baryons(particles)
        sim.audit_energy_events = audit
        sim.initialize_simulation()
        sim.evolution.scribe.snapshot_directory = tmp                 # evolve() sets it; the call below does not go through evolve
    return sim


def check_cooling_restart(tmp):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-5, 5)] * 3, N=8, total_time=0.004, h=0.001,
                               use_gravity=False, output_root=tmp)
        gas = Fluid(sim, rho=cp.full((8,) * 3, 10.0), cs=1.0, tcool=0.1)
        sim.add_baryons(gas)
        sim.audit_energy_events = True
        sim.evolve(save_every=2, diagnostics_every=2)
        checkpoint = Path(sim.snapshot_directory) / "checkpoints" / "step_00000002"
        resumed_output = Path(tmp) / "resumed_cooling"
        resumed = Simulation_Class.from_checkpoint(checkpoint, output_directory=resumed_output)
        resumed.audit_energy_events = True
        gas_r = resumed.baryonic_matter[0]
        radiated_before = gas_r.E_radiated
        resumed.resume()
    with (resumed_output / "energy_events.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["event"] for r in rows] == ["audit_restart", "between_events"]
    assert int(rows[0]["step"]) == 2 and int(rows[1]["step"]) == 4
    radiated = float(rows[1]["dE_gas_radiated"])
    assert radiated > 0.0 and abs(radiated - (gas_r.E_radiated - radiated_before)) < 1e-10
    assert abs(float(rows[1]["dE_mech"]) + radiated) < 1e-10
    assert float(rows[1]["dE_ledger"]) == float(rows[1]["dE_gas_guard"]) == 0.0
    print(f"PASS: the first interval after restart records {radiated:.6e} of gas cooling alongside the residual")


def main():
    tmp = tempfile.mkdtemp(prefix="energy_audit_merge_")
    try:
        sim = build(True, tmp)
        evo = sim.evolution
        formed_sinks = []
        original = evo._form_sinks
        evo._form_sinks = lambda wfs=None: (lambda r: (formed_sinks.append(evo.sink_system.N if evo.sink_system is not None else 0), r)[1])(original(wfs))
        evo._audit_step = 0
        before = evo._audit_snapshot([])
        with contextlib.redirect_stdout(io.StringIO()):
            created = evo._check_and_form_sinks(0)
        after = evo._audit_snapshot([])
        sink = evo.sink_system
        print(f"1 sinks right after the formation: {formed_sinks[0]}, after the merger: {sink.N}; mass {float(sink.masses.sum()):.4e} "
              f"(particles {MASS_EACH * len(POSITIONS):.4e})")
        assert created and formed_sinks[0] == 2 and sink.N == 1, "set-up: the formation must make two sinks that merge into one"

        rows = list(csv.DictReader(open(Path(tmp) / "energy_events.csv", newline="")))
        rows = [r for r in rows if r["event"] != "between_events"]
        assert [r["event"] for r in rows] == ["formation", "merging_after_formation"], [r["event"] for r in rows]
        form, merge = rows
        f = lambda r, c: float(r[c]) if r[c] != "" else 0.0
        assert int(form["order"]) + 1 == int(merge["order"]) and form["step"] == merge["step"]
        assert f(form, "dN_particles") == -len(POSITIONS) and f(merge, "dN_particles") == 0.0 and f(merge, "dL_merge") != 0.0
        print(f"2 rows: {form['event']} (order {form['order']}, dN {form['dN_particles']}, sum {f(form, 'sum'):+.4e}), "
              f"{merge['event']} (order {merge['order']}, dL_merge {f(merge, 'dL_merge'):+.4e}, sum {f(merge, 'sum'):+.4e})")

        scale = max(abs(before[k]) for k in MECH) + max(abs(f(r, "sum")) for r in rows)
        mech_total = sum(after[k] - before[k] for k in MECH)
        ledger_total = sum(after[k] - before[k] for k in LEDGER)
        mech_rows, ledger_rows = f(form, "dE_mech") + f(merge, "dE_mech"), f(form, "dE_ledger") + f(merge, "dE_ledger")
        print(f"3 combined pre/post: mechanical {mech_total:+.9e}, ledger {ledger_total:+.9e}; rows: {mech_rows:+.9e}, {ledger_rows:+.9e}")
        assert abs(mech_total - mech_rows) <= TOLERANCE * scale and abs(ledger_total - ledger_rows) <= TOLERANCE * scale
        for column, key in COLUMNS.items():
            assert abs((after[key] - before[key]) - (f(form, column) + f(merge, column))) <= TOLERANCE * scale, f"column {column}"
        # 4
        assert abs(f(merge, "dE_mech")) > 1.0e-6 * scale or abs(f(merge, "dE_ledger")) > 1.0e-6 * scale, "the merging row is empty"
        assert abs(f(merge, "sum") - (mech_total + ledger_total)) > 1.0e-6 * scale, "the merging row alone must not be the combined change"
        print(f"4 merging row alone {f(merge, 'sum'):+.4e} differs from the combined {mech_total + ledger_total:+.4e}")

        tmp_off = tempfile.mkdtemp(prefix="energy_audit_merge_off_")
        try:
            sim_off = build(False, tmp_off)
            with contextlib.redirect_stdout(io.StringIO()):
                created_off = sim_off.evolution._check_and_form_sinks(0)
            sink_off = sim_off.evolution.sink_system
            assert created_off and sink_off.N == 1 and not (Path(tmp_off) / "energy_events.csv").exists()
            assert np.array_equal(cp.asnumpy(sink_off.masses), cp.asnumpy(sink.masses)) and np.array_equal(cp.asnumpy(sink_off.positions), cp.asnumpy(sink.positions))
            print("5 audit off: no file, the same single sink (mass and position identical)")
        finally:
            shutil.rmtree(tmp_off, ignore_errors=True)
        # 6 static potential: compare with the main diagnostic, not with the audit's own snapshot
        tmp_static = tempfile.mkdtemp(prefix="energy_audit_merge_static_")
        try:
            sim_s = build(True, tmp_static, static=static_well)
            evo_s = sim_s.evolution
            evo_s._audit_step = 0
            main_energy = lambda: (lambda v: (float(v["K_total"] + v["W"] + v["U_iso"]), float(v["E_diss"])))(evo_s.diagnostics.compute_energy([], evo_s._compute_total_density([])))
            mech0, led0 = main_energy()
            with contextlib.redirect_stdout(io.StringIO()):
                evo_s._check_and_form_sinks(0)
            mech1, led1 = main_energy()
            rows_s = [r for r in csv.DictReader(open(Path(tmp_static) / "energy_events.csv", newline="")) if r["event"] != "between_events"]
            assert [r["event"] for r in rows_s] == ["formation", "merging_after_formation"]
            total_rows = sum(f(r, "sum") for r in rows_s)
            main_change = (mech1 - mech0) + (led1 - led0)
            scale_s = max(abs(mech0), abs(mech1), abs(main_change))
            print(f"6 static potential: rows add up to {total_rows:+.9e}; main diagnostic K + W(with static) + U + E_diss changed by {main_change:+.9e}; "
                  f"dW_static at the formation {f(rows_s[0], 'dW_static'):+.4e}")
            assert abs(f(rows_s[0], "dW_static")) > 1.0e-6 * scale_s, "the static term is missing from the formation row"
            assert abs(total_rows - main_change) <= TOLERANCE * scale_s, "the rows do not add up to the change of the main diagnostic with a static potential"
        finally:
            shutil.rmtree(tmp_static, ignore_errors=True)
        # 7 old-header file in the output directory
        tmp_old = tempfile.mkdtemp(prefix="energy_audit_merge_old_")
        try:
            sim_o = build(True, tmp_old)
            evo_o = sim_o.evolution
            evo_o._audit_step = 0
            columns = list(evo_o.AUDIT_COLUMNS)
            old_header = [c for c in columns if c not in ("dW_static", "dU_self", "dE_gas_radiated", "dE_gas_guard")]
            old_path = Path(tmp_old) / "energy_events.csv"
            old_bytes = (",".join(old_header) + "\n" + ",".join(["1"] * len(old_header)) + "\n").encode()
            old_path.write_bytes(old_bytes)
            with contextlib.redirect_stdout(io.StringIO()):
                evo_o._check_and_form_sinks(0)
            new_path = Path(tmp_old) / "energy_events_2.csv"
            assert old_path.read_bytes() == old_bytes, "the old-header file was modified"
            assert new_path.exists(), "no new file was started for the new header"
            rows_o = list(csv.DictReader(open(new_path, newline="")))
            assert list(rows_o[0].keys()) == columns and [r["event"] for r in rows_o if r["event"] != "between_events"] == ["formation", "merging_after_formation"]
            assert all(None not in r and len(r) == len(columns) for r in rows_o), "shifted or missing columns"
            evo_o._audit_write(dict(step=1, order=0, event="between_events", dW_static=7.0))      # a later row goes to the same new file
            rows_after = list(csv.DictReader(open(new_path, newline="")))
            assert len(rows_after) == len(rows_o) + 1 and float(rows_after[-1]["dW_static"]) == 7.0
            print(f"7 old-header file untouched ({len(old_header)} columns); new rows in {new_path.name} ({len(columns)} columns), later rows appended there")
        finally:
            shutil.rmtree(tmp_old, ignore_errors=True)
        check_cooling_restart(tmp)
        print("PASS: formation and the merger that follows it are two audit rows that add up to the combined change")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

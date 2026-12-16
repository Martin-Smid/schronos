"""Test: the optional per-event energy audit (sim.audit_energy_events -> energy_events.csv, Evolution._audit_event / _audit_sample).

Setup
    A cold particle cloud (1e10 Msun, R = 4 kpc) collapses into one sink (formation), the sink captures particles, absorbs ULDM and
    drains its reservoir; a 5e7 soliton provides the ULDM. The run is done twice: audit off and audit on.

Checks
    1 the audit changes no physics: particle count, sink masses and positions are identical; ULDM field, sink velocity and ledger
      entries agree to 1e-9 (two identical runs already differ at 1e-11: unordered GPU atomic additions in the particle deposit)
    2 audit off writes no file; audit on writes energy_events.csv with rows for formation, particle capture, ULDM absorption and drain
    3 formation and capture: the ledger increment is the kinetic energy that the merge removed (dE_ledger = -(dK_sink + dK_nonsink_baryons)),
      so the gravitational change (self and cross terms, listed separately) is exactly the "sum" column
    4 ULDM absorption is labelled as the measured pre/post diagnostic change (its sum is zero by construction)
    5 the reservoir drain moves mass reservoir -> BH (dM_bh = -dM_res > 0) and leaves the total mass of the sink unchanged
    6 reconciliation against the independent energy.csv: the sum of all event rows and "between_events" rows between the first and
      last energy sample equals the change of E_tot_cons (K + W + U_iso + E_diss) logged by the run"""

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
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

BOX, N_GRID, MASS, RADIUS, N_PARTICLES, G_NEWTON = 10.0, 32, 1.0e10, 4.0, 10000, 4.498e-6
T_FF = (3.0 * np.pi / (32.0 * G_NEWTON * MASS / (4.0 / 3.0 * np.pi * RADIUS ** 3))) ** 0.5
H = T_FF / 200.0
STEPS = 215                                   # the sink forms at about 0.925 t_ff = step 185, then 30 steps of capture / absorption / drain
DIAGNOSTICS_EVERY = 5
TOLERANCE = 1.0e-9                            # relative to the largest energy of the run

output_dirs = []


def run(audit):
    tmp = tempfile.mkdtemp(prefix="energy_audit_")
    output_dirs.append(tmp)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N_GRID, total_time=STEPS * H, h=H, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, output_root=tmp,
                               sink_formation=dict(density_threshold=1.0e9, consecutive_steps=3, check_interval=5))
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        cp.random.seed(0)
        particles = Baryons(sim, N_particles=N_PARTICLES, total_mass=MASS, init_profile="spherical_clump", center=(0, 0, 0), radius=RADIUS,
                            velocity=(0, 0, 0))
        sim.add_baryons(particles)
        sim.sink_accretion = True
        sim.sink_accretion_uldm = True
        sim.audit_energy_events = audit
        sim.initialize_simulation()
        sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=DIAGNOSTICS_EVERY)
    sink = sim.evolution.sink_system
    state = dict(psi=cp.asnumpy(sim.wave_functions[0].psi), n=particles.N, mass_bh=cp.asnumpy(sink.mass_bh), mass_res=cp.asnumpy(sink.mass_res),
                 v=cp.asnumpy(sink.velocities), x=cp.asnumpy(sink.positions),
                 ledger=[float(sink.E_diss_formation_total), float(sink.E_diss_kin_total), float(sink.E_diss_uldm_total)])
    directory = Path(sim.evolution.scribe.snapshot_directory)
    return state, directory


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    try:
        off_state, off_dir = run(False)
        on_state, on_dir = run(True)
        # 1
        # two identical runs of this problem differ at the 1e-11 (psi) / 1e-16 (v) level (GPU atomic additions in the particle deposit are
        # not ordered), so "no physics change" is tested at 1e-9 relative and the discrete quantities exactly
        close = lambda a, b: float(np.abs(a - b).max()) <= 1.0e-9 * float(np.abs(a).max())
        same = (off_state["n"] == on_state["n"] and np.array_equal(off_state["mass_bh"], on_state["mass_bh"])
                and np.array_equal(off_state["mass_res"], on_state["mass_res"]) and np.array_equal(off_state["x"], on_state["x"])
                and close(off_state["psi"], on_state["psi"]) and close(off_state["v"], on_state["v"])
                and all(abs(a - b) <= 1.0e-9 * max(abs(c) for c in off_state["ledger"]) for a, b in zip(off_state["ledger"], on_state["ledger"])))   # E_uldm is a difference of two huge numbers
        print(f"1 audit off vs on: particle count, sink masses and positions identical; psi, sink velocity and ledger within 1e-9: {same}")
        assert same, "the audit changed the simulation"
        # 2
        assert not (off_dir / "energy_events.csv").exists(), "the audit wrote a file although it was off"
        rows = read_csv(on_dir / "energy_events.csv")
        events = {}
        for r in rows:
            events.setdefault(r["event"], []).append(r)
        print("2 rows per event: " + ", ".join(f"{k}: {len(v)}" for k, v in events.items()))
        for name in ("formation", "capture_particles", "uldm_absorption", "reservoir_drain", "between_events"):
            assert name in events, f"no '{name}' rows in energy_events.csv"
        f = lambda r, c: float(r[c]) if r[c] != "" else 0.0
        scale = max(abs(f(r, "dE_mech")) for r in rows) or 1.0
        # 3
        formation = events["formation"][0]
        captures = events["capture_particles"]
        for r in [formation] + captures:
            booked = f(r, "dE_ledger")
            lost = -(f(r, "dK_sink") + f(r, "dK_nonsink_baryons"))
            assert abs(booked - lost) <= TOLERANCE * scale, f"step {r['step']}: ledger {booked:.9e} is not the kinetic energy lost {lost:.9e}"
            assert abs(f(r, "sum") - (f(r, "dW_grid_self") + f(r, "dW_sink_self") + f(r, "dW_cross") + f(r, "dW_static") + f(r, "dU_iso") + f(r, "dK_waves"))) <= TOLERANCE * scale
        print(f"3 formation (step {formation['step']}): dN {formation['dN_particles']}, ledger {f(formation, 'dE_ledger'):.4e} = kinetic energy lost; "
              f"dW grid/sink/cross {f(formation, 'dW_grid_self'):+.4e} / {f(formation, 'dW_sink_self'):+.4e} / {f(formation, 'dW_cross'):+.4e}, "
              f"sum {f(formation, 'sum'):+.4e}; {len(captures)} capture rows")
        assert f(formation, "dN_particles") < 0 and abs(f(formation, "sum")) > 1.0e-6 * abs(f(formation, "dE_ledger"))
        # 4
        uldm = events["uldm_absorption"]
        assert all(r["ledger_kind"] == "measured_prepost_diagnostic_change" for r in uldm)
        assert all(abs(f(r, "sum")) <= TOLERANCE * scale for r in uldm)
        assert all(f(r, "dM_psi") < 0.0 for r in uldm), "the audit missed a represented field loss"
        print(f"4 ULDM absorption: {len(uldm)} rows labelled '{uldm[0]['ledger_kind']}', max |sum| {max(abs(f(r, 'sum')) for r in uldm):.2e}")
        # 5
        drains = events["reservoir_drain"]
        assert all(f(r, "dM_bh") > 0.0 and f(r, "dM_res") < 0.0 and abs(f(r, "dM_bh") + f(r, "dM_res")) <= 1.0e-6 * f(r, "dM_bh") for r in drains)
        print(f"5 reservoir drain: {len(drains)} rows, dM_bh {f(drains[0], 'dM_bh'):.3e} = -dM_res {-f(drains[0], 'dM_res'):.3e} per call")
        # 6 reconciliation with the independent energy.csv
        with open(on_dir / "energy.csv", newline="") as handle:
            energy = list(csv.DictReader(handle))
        cons = [float(r["E_tot_cons"]) for r in energy]
        assert int(round(float(energy[-1]["time"]) / H)) == STEPS, "the last energy sample must close the run (all events are before it)"
        total = sum(f(r, "sum") for r in rows)
        change = cons[-1] - cons[0]
        print(f"6 sum of all rows {total:+.9e} vs change of E_tot_cons in energy.csv {change:+.9e} (difference {abs(total - change) / abs(change):.1e} of it)")
        assert abs(total - change) <= TOLERANCE * max(abs(change), scale), "the audit rows do not add up to the logged change of E_tot_cons"
        between = [f(r, "sum") for r in events["between_events"]]
        print(f"   between_events residuals: {len(between)} rows, max |.| {max(abs(b) for b in between):.3e}, sum {sum(between):+.3e}")
        print("PASS: per-event energy audit (no physics change, ledger increment vs mechanical change, reconciliation with energy.csv)")
    finally:
        for directory in output_dirs:
            shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    main()

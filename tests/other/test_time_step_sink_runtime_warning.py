"""Check: a runtime warning (not an error) when h * max|phi_sink + phi_grav| / h_bar_tilde exceeds the phase-step limit.

check_time_step_restriction leaves the analytic sink potential out (initial state only). Evolution checks it during the run,
every PHASE_CHECK_EVERY steps, and prints one warning per run with the step number.
    1) a heavy sink with a small softening: exactly one "phase step" warning (with the step number), the run goes on,
    2) a light sink (same set-up): no warning,
    3) no sink: no warning,
    4) use_gravity=False: no warning (the sink potential is off then),
    5) a light sink with a large uniform static potential: one warning (the static potential counts like in
       check_time_step_restriction); with a small one: none."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

L = 10.0
N_GRID = 16
H = 1.0e-3
STEPS = 25
MARKER = "phase step"


def run(root, sink_mass, use_gravity=True, static_factor=None):
    """Evolve a baryons-only run and return everything it printed. static_factor: uniform static potential in units of the
    phase-step limit pi * h_bar_tilde / H (above 1 it exceeds the runtime limit; a uniform value exerts no force)."""
    out = io.StringIO()
    with redirect_stdout(out):
        sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N_GRID, total_time=STEPS * H, h=H,
                               use_gravity=use_gravity, use_sponge=False, output_root=root,
                               static_potential=None if static_factor is None else
                               (lambda s: np.full((N_GRID,) * 3, static_factor * np.pi * s.h_bar_tilde / H)))
        sim.strict_time_step = False        # the initial check sees the same static potential and would raise
        if sink_mass is not None:
            sim.add_baryons(SinkNBody(simulation=sim, N_sinks=1, initial_masses=[sink_mass], initial_positions=[[0.0, 0.0, 0.0]],
                                      initial_velocities=[[0.0, 0.0, 0.0]], softening_bh=0.05))
        sim.initialize_simulation()
        sim.evolution.evolve([], save_every=STEPS, diagnostics_every=STEPS)
    return out.getvalue()


def main():
    tmp = tempfile.mkdtemp(prefix="time_step_sink_warning_")
    try:
        text = run(tmp, 1.0e12)
        lines = [l for l in text.splitlines() if MARKER in l]
        print(f"heavy sink: {len(lines)} warning line(s): {lines}")
        assert len(lines) == 1, "a heavy compact sink must give exactly one phase-step warning per run"
        assert "step 0" in lines[0], "the warning must name the step"

        text = run(tmp, 1.0e2)
        assert MARKER not in text, "a light sink must not warn"
        text = run(tmp, None)
        assert MARKER not in text, "no sink: nothing to warn about"
        text = run(tmp, 1.0e12, use_gravity=False)
        assert MARKER not in text, "use_gravity=False: the sink potential is off, no warning"
        text = run(tmp, 1.0e2, static_factor=2.0)
        lines = [l for l in text.splitlines() if MARKER in l]
        assert len(lines) == 1, f"a light sink with a large static potential must warn once, got {lines}"
        text = run(tmp, 1.0e2, static_factor=0.1)
        assert MARKER not in text, "a small static potential must not warn"
        print("PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

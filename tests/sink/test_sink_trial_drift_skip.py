"""Check: with only psi and sinks the time-centred step skips the trial drift of the sinks (the environment field of the end
of the step depends on the drifted psi only), and the result is BITWISE equal to the full predictor.

The full predictor is forced by evaluating the runtime phase check at every step (Evolution_Class.PHASE_CHECK_EVERY = 1), which
needs the sink potential at the trial positions. The optimised run checks the phase every 10**9 steps (only step 0, which also
takes the full path). Compared bit for bit after every step: psi, sink positions, velocities, masses, pending increments.
Also checked: psi drifts exactly once per step in both runs, the optimised run really drops the trial drift (fewer sink drifts and
sink potentials), and the full path is kept with a gas component or with N-body particles next to the sinks."""
from pathlib import Path
import contextlib
import io
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Evolution_Class import Evolution_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

STEPS = 12
H = 1.0e-3
HALF_BOX = 5.0
SINK_ARRAYS = ("positions", "velocities", "masses", "mass_bh", "mass_res", "mass_bh_pending", "mass_res_pending", "velocity_pending")


def well(sim):
    x, y, z = sim.grids
    return 1.0e-2 * sum(1.0 - cp.cos(np.pi * g / HALF_BOX) for g in (x, y, z))


def build(root, smooth, centered, static, extra=None):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-HALF_BOX, HALF_BOX)] * 3,
            N=16,
            total_time=STEPS * H,
            h=H,
            use_gravity=True,
            use_sponge=False,
            static_potential=well if static else None,
            output_root=root,
        )
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim,
            packet_type="schronos/solitons/GroundState(1).dat",
            means=[0, 0, 0],
            st_deviations=[0.5] * 3,
            momenta=[0, 0, 0],
            mass=1,
            omega=1,
            spin=0,
            desired_soliton_mass=5.0e7,
            random_seed=1,
        ))
        if extra == "gas":
            x, y, z = [cp.asarray(g) for g in sim.grids]
            sim.add_baryons(Fluid(
                simulation=sim,
                rho=1.0e3 * (1.0 + 0.3 * cp.sin(x) * cp.cos(y)),
                vx=0.5 * y,
                vy=-0.5 * x,
                vz=0.1 * z,
                cs=10.0,
                gamma=5.0 / 3.0,
                name="gas",
            ))
        if extra == "particles":
            cp.random.seed(5)
            sim.add_baryons(Baryons(sim, 50, 1.0e6, init_profile="hernquist", scale_radius=1.0, center=(0.5, 0.0, 0.0), vel_sigma=0.1))
        rng = np.random.RandomState(4)
        masses = 1.0e8 * (1.0 + rng.rand(3))
        sink = SinkNBody(
            simulation=sim,
            N_sinks=3,
            initial_masses=masses.tolist(),
            initial_positions=rng.uniform(-3.0, 3.0, (3, 3)).tolist(),
            initial_velocities=(0.05 * rng.randn(3, 3)).tolist(),
            softening_bh=0.4,
            softening_cusp=1.0,
            smooth_force=smooth,
        )
        sim.add_baryons(sink)
        sim.baryon_time_centered_force = centered
        sim.sink_accretion = True
        sim.initialize_simulation()
        sink.mass_res = 0.3 * sink.masses
        sink.mass_bh = 0.7 * sink.masses
    return sim


def run(phase_every, **kwargs):
    counts = {"psi_drift": 0, "sink_drift": 0, "sink_potential": 0}
    history = []
    original = {name: getattr(cls, name) for cls, name in (
        (Evolution_Class, "_drift_all_wave_functions"), (Evolution_Class, "_compute_sink_potential_analytic_kspace"),
        (SinkNBody, "drift"), (Evolution_Class, "_perform_evolution_step"))}

    def counted(cls, name, key):
        function = original[name]

        def wrapper(*args, **kw):
            counts[key] += 1
            return function(*args, **kw)
        setattr(cls, name, wrapper)

    with tempfile.TemporaryDirectory() as root:
        sim = build(root, **kwargs)
        sim.evolution.PHASE_CHECK_EVERY = phase_every
        counted(Evolution_Class, "_drift_all_wave_functions", "psi_drift")
        counted(Evolution_Class, "_compute_sink_potential_analytic_kspace", "sink_potential")
        counted(SinkNBody, "drift", "sink_drift")

        def step(self, *args, **kw):
            result = original["_perform_evolution_step"](self, *args, **kw)
            sink = sim.baryonic_matter[-1]
            history.append([cp.asnumpy(sim.wave_functions[0].psi)] + [cp.asnumpy(getattr(sink, name)) for name in SINK_ARRAYS])
            return result
        Evolution_Class._perform_evolution_step = step
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                sim.evolve(save_every=10 ** 9, diagnostics_every=10 ** 9)
        finally:
            for (cls, name) in ((Evolution_Class, "_drift_all_wave_functions"), (Evolution_Class, "_compute_sink_potential_analytic_kspace"),
                                (SinkNBody, "drift"), (Evolution_Class, "_perform_evolution_step")):
                setattr(cls, name, original[name])
    return counts, history


def main():
    cases = [
        dict(smooth=True, centered=True, static=False),
        dict(smooth=False, centered=True, static=True),
        dict(smooth=True, centered=False, static=False),
    ]
    for case in cases:
        fast_counts, fast = run(10 ** 9, **case)
        full_counts, full = run(1, **case)
        label = str(case)
        assert len(fast) == len(full) == STEPS, label
        for step, (a, b) in enumerate(zip(fast, full)):
            for name, x, y in zip(("psi",) + SINK_ARRAYS, a, b):
                assert np.array_equal(x, y), f"{label}: {name} differs after step {step}, max diff {float(np.abs(x - y).max()):.3e}"
        assert fast_counts["psi_drift"] == full_counts["psi_drift"] == STEPS, (label, fast_counts, full_counts)
        if case["centered"]:
            assert fast_counts["sink_drift"] == full_counts["sink_drift"] - (STEPS - 1), (label, fast_counts, full_counts)
            assert fast_counts["sink_potential"] < full_counts["sink_potential"], (label, fast_counts, full_counts)
        else:
            assert fast_counts == full_counts, (label, fast_counts, full_counts)
        print(f"  {label}: {STEPS} steps bitwise equal; sink drifts {fast_counts['sink_drift']} vs {full_counts['sink_drift']}, "
              f"sink potentials {fast_counts['sink_potential']} vs {full_counts['sink_potential']}")
    # a gas component or N-body particles keep the full predictor: no step may skip the trial drift
    for extra in ("gas", "particles"):
        counts, _ = run(10 ** 9, smooth=True, centered=True, static=False, extra=extra)
        assert counts["sink_drift"] == 2 * STEPS, (extra, counts)
    print("PASS: the optimised psi + sink step equals the full predictor bitwise; gas and particles keep the full path")


if __name__ == "__main__":
    main()

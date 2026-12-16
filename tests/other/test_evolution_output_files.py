"""Test: output files and radial-profile centre written by Evolution_Class.evolve.

Checks
    1) particle_trajectory.csv of a single-particle run has one row for every time 0 ... total_time, also when save_every does
       not divide num_steps (the last position is logged and the buffer is flushed after the loop),
    2) max_locations.txt has the row for t = 0 exactly once and num_steps + 1 rows (t = 0 ... total_time), dim 3,
    3) after a resume into a new output_directory energy.csv, max_locations.txt, rotational_velocity.dat and
       particle_trajectory.csv start with their header line,
    4) at a save step the radial profile is centred on the density maximum of the state that is saved (a moving soliton:
       the centre handed to the profile equals the argmax of the saved total_density snapshot)."""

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

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

N_GRID = 16
H = 1.0e-3
NUM_STEPS = 10
MOMENTUM = 50.0                       # with means x = 1.77 the density maximum moves from cell 9 to cell 10 at step 6 (N = 16, h = 1e-3)


def build(output_root, momentum=0.0, particle=False):
    sim = Simulation_Class(
        dim=3, boundaries=[(-9.6, 9.6)] * 3, N=N_GRID, total_time=NUM_STEPS * H, h=H, order_of_evolution=2,
        use_gravity=True, use_units=True, use_sponge=False, self_int=False, m_s=2.5e-22, output_root=output_root,
    )
    sim.add_wave_vector(Wave_vector_class(
        packet_type="schronos/solitons/GroundState(1).dat", means=[1.77, 0, 0], st_deviations=[0.5, 0.5, 0.5],
        simulation=sim, mass=1, omega=1, momenta=[momentum, 0.0, 0], spin=0, desired_soliton_mass=5.0e7,
    ))
    if particle:
        sim.add_baryons(Baryons(simulation=sim, N_particles=1, total_mass=1.0, init_profile="uniform"))
    return sim


def data_lines(path):
    return [line for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]


def first_line(path):
    return Path(path).read_text().splitlines()[0]


def main():
    log = io.StringIO()
    tmp = tempfile.mkdtemp(prefix="evolution_output_test_")
    try:
        # 1) single particle, save_every = 4 does not divide 10
        with redirect_stdout(log):
            sim = build(str(Path(tmp) / "particle"), particle=True)
            sim.initialize_simulation()
            sim.evolution.evolve(sim.wave_functions, save_every=4, diagnostics_every=5)
        rows = data_lines(Path(sim.evolution.scribe.snapshot_directory) / "particle_trajectory.csv")[1:]   # [0] is the header
        times = [float(row.split(",")[0]) for row in rows]
        expected = [i * H for i in range(NUM_STEPS + 1)]
        assert len(times) == NUM_STEPS + 1 and np.allclose(times, expected, rtol=0, atol=1e-12), \
            f"trajectory times {times}, expected 0 ... {NUM_STEPS * H}"

        # 2) + 4) moving soliton, a snapshot and a profile at every step
        centres = {}
        with redirect_stdout(log):
            sim = build(str(Path(tmp) / "uldm"), momentum=MOMENTUM)
            sim.initialize_simulation()
            original = sim.evolution._compute_and_save_radial_profile

            def spy(total_density, current_time, ix, iy, iz, *args, **kwargs):
                centres[round(current_time / H)] = (int(ix), int(iy), int(iz))
                return original(total_density, current_time, ix, iy, iz, *args, **kwargs)

            sim.evolution._compute_and_save_radial_profile = spy
            sim.evolution.evolve(sim.wave_functions, save_every=1, diagnostics_every=5)
        run = Path(sim.evolution.scribe.snapshot_directory)

        rows = data_lines(run / "max_locations.txt")
        times = [float(row.split(",")[0]) for row in rows]
        assert times.count(0.0) == 1, f"the row for t = 0 must appear once, found {times.count(0.0)}"
        assert len(rows) == NUM_STEPS + 1, f"max_locations.txt has {len(rows)} rows, expected {NUM_STEPS + 1}"
        assert np.allclose(times, [i * H for i in range(NUM_STEPS + 1)], rtol=0, atol=1e-12), f"max_locations times {times}"

        def peak_of(name):
            density = np.load(run / name)
            return tuple(int(i) for i in np.unravel_index(np.argmax(density), density.shape))

        peaks = {k: peak_of(f"total_density_snapshot_at_time_{k * H:.6f}.npy") for k in range(1, NUM_STEPS)}
        peaks[0] = peak_of("total_density_snapshot_at_time_0.npy")
        assert len(set(peaks.values())) > 1, "the density maximum did not change cell: the check of the profile centre would be empty"
        wrong = {k: (centres[k], peaks[k]) for k in range(1, NUM_STEPS) if centres[k] != peaks[k]}
        assert not wrong, f"profile centre (used, maximum of the saved state) differs at steps {wrong}"

        # 3) resume from the step-5 checkpoint into a new output_directory
        new_dir = Path(tmp) / "resumed"
        with redirect_stdout(log):
            resumed = Simulation_Class.from_checkpoint(run / "checkpoints" / "step_00000005", output_directory=new_dir)
            resumed.resume()
        for name, start in (("energy.csv", "time,K_total"), ("max_locations.txt", "# time, ix"),
                            ("rotational_velocity.dat", "time,component,R"), ("particle_trajectory.csv", "time,x,y,z")):
            assert (new_dir / name).exists(), f"{name} missing after resume into a new directory"
            assert first_line(new_dir / name).startswith(start), f"{name} starts with {first_line(new_dir / name)!r}, no header"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)                                       # the test leaves no output behind
    print("PASS: trajectory rows 0 ... total_time, t = 0 once in max_locations.txt, headers after resume, profile centred on the saved maximum")


if __name__ == "__main__":
    main()

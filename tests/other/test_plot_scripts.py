"""CPU smoke test for the plotting commands. Run directly from a checkout."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

PLOTS = Path(__file__).resolve().parents[2] / "plots"


def test_plot_scripts():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = root / "data" / "simulation_20260101"
        profiles = run / "density_profiles"
        profiles.mkdir(parents=True)
        newer = run.parent / "simulation_20260102"
        newer.mkdir()
        (newer / "max_values.csv").write_text(",N4\n,s=0\n")
        (newer / "energy.csv").write_text("time,E_total\n")
        (run / "max_values.csv").write_text("# maxima\n,N4\n,s=0\n0,1\n1,16\n")
        (run / "energy.csv").write_text(
            "time,K_total,W,U_iso,E_total,K_flow,U_quantum,K_baryons,W_self,W_static,W_over_E,E_diss,E_tot_cons\n"
            "0,1,-2,0,-1,0,1,0,-2,0,-2,0,-1\n1,2,-3,0,-1,1,1,0,-3,0,-3,0,-1\n"
        )
        (profiles / "density_data_at_time_1.000000.csv").write_text("radius,density\n0.1,2\n1,1\n")
        (run / "rotational_velocity.dat").write_text(
            "time,component,R,vphi_mean,vphi_std,weight\n1,gas,1,3,1,2\n1,gas,2,4,1,3\n"
        )
        (run / "particle_trajectory.csv").write_text("time,x,y,z\n0,0,1,0\n1,1,0,1\n")
        (run / "max_locations.txt").write_text("# time, ix, iy, x, y\n0,0,1,0,1\n1,1,0,1,0\n")
        field = np.arange(1, 65).reshape(4, 4, 4).astype(float)
        for component, values in [("wf_0", 1j * field), ("wf_1", field),
                                  ("baryons", field), ("total_density", field + 2 * field**2)]:
            np.save(run / f"{component}_snapshot_step_00000010_at_time_1.000000.npy", values)

        sys.path.insert(0, str(PLOTS.parent))
        try:
            from plots.plot_from_snapshot import read_density, snapshot_fields, snapshot_frames
        finally:
            sys.path.pop(0)
        frames = snapshot_frames(run)
        config = {"wave_functions": [{"multiplicity": 2}, {"multiplicity": 1}]}
        for component, expected in (("uldm", 5 * field**2), ("baryons", field), ("all", field + 2 * field**2)):
            fields = snapshot_fields(frames, component, config)
            density, shape = read_density(fields[(1.0, 10)], z_index=1)
            assert shape == field.shape
            np.testing.assert_allclose(density, expected[:, :, 1])

        def check(script, *args):
            output = root / f"{script}_{'_'.join(args).replace(os.sep, '-')}.png"
            subprocess.run(
                [sys.executable, "-B", str(PLOTS / f"{script}.py"), *args, "--no-show", "--output", str(output)],
                cwd=root, env=dict(os.environ, MPLBACKEND="Agg"), check=True,
            )
            assert output.read_bytes().startswith(b"\x89PNG")

        for script in ("plot_max_values", "plot_density", "plot_energies", "plot_rot_curves",
                       "plot_particle_trajectory", "trajectory_plotting", "plot_from_snapshot"):
            check(script)
        for component in ("baryons", "uldm"):
            check("plot_from_snapshot", str(run.relative_to(root)), "--component", component)
        check("plot_max_values", run.name)


if __name__ == "__main__":
    test_plot_scripts()
    print("PASS")

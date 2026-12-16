"""Check: a soliton profile is rescaled to desired_soliton_mass whatever the working directory (regression).

The decision to rescale used os.path.isfile(packet_type) on the raw string, so the packaged profile
'schronos/solitons/GroundState(1).dat' was loaded (importlib.resources) but NOT rescaled when the working directory was not the
repository root. Now Packet records the resolved file (Packet.profile_path) and Wave_function rescales whenever it is set.
    1) from the repository root and from an unrelated directory the relative packaged path gives bitwise the same psi, rescaled
       (scaling_lambda = desired / profile mass, grid mass within a few percent of desired),
    2) an absolute path and pathlib.Path of the packaged file give the same psi,
    3) a user profile (a copy with another name) in the unrelated directory is rescaled the same way,
    4) a missing packaged or user profile raises FileNotFoundError, never another profile,
    5) without physical units nothing is rescaled (the raw profile is used)."""
import io
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from importlib.resources import files
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

RELATIVE = "schronos/solitons/GroundState(1).dat"
MASS = 5.3e7


def build(packet_type, use_units=True, mass=MASS):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-10.0, 10.0)] * 3,
            N=48,
            total_time=0.01,
            h=0.01,
            use_gravity=True,
            m_s=2.5e-22,
            use_sponge=False,
            self_int=False,
            use_units=use_units,
        )
        wave = Wave_vector_class(
            simulation=sim,
            packet_type=packet_type,
            means=[0, 0, 0],
            st_deviations=[0.5] * 3,
            momenta=[0, 0, 0],
            mass=1,
            omega=1,
            spin=0,
            desired_soliton_mass=mass,
        ).wave_vector[0]
    return wave


def same(a, b):
    """Equal moduli (the global phase of a component is drawn at random)."""
    return np.allclose(np.abs(a.psi), np.abs(b.psi), rtol=1e-12, atol=0.0)


def main():
    start = os.getcwd()
    tmp = Path(tempfile.mkdtemp(prefix="soliton_cwd_"))
    packaged = files("schronos").joinpath("solitons", "GroundState(1).dat")
    try:
        os.chdir(PROJECT_ROOT)
        root = build(RELATIVE)
        assert hasattr(root, "scaling_lambda"), "the profile must be rescaled from the repository root"
        os.chdir(tmp)                                           # a directory that contains no 'schronos/solitons'
        elsewhere = build(RELATIVE)
        assert hasattr(elsewhere, "scaling_lambda"), "the profile was not rescaled outside the repository root"
        assert same(root, elsewhere), "psi depends on the working directory"
        assert abs(elsewhere.scaling_lambda - MASS / elsewhere.soliton_mass) < 1e-12
        grid_mass = float(elsewhere.calculate_soliton_mass())
        assert abs(grid_mass / MASS - 1) < 0.05, f"grid mass {grid_mass:.4e} vs desired {MASS:.4e}"

        for variant in (str(packaged), packaged):               # absolute string and pathlib.Path
            other = build(variant)
            assert same(other, root), f"absolute path {type(variant).__name__} gives another psi"

        custom = tmp / "my_profile.dat"
        shutil.copy(packaged, custom)
        for variant in ("my_profile.dat", str(custom)):
            other = build(variant)
            assert same(other, root), "a user profile is not rescaled like the packaged one"

        for missing in ("schronos/solitons/NoSuchProfile.dat", "no_such_profile.dat"):
            try:
                build(missing)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError(f"'{missing}' must raise FileNotFoundError")

        raw = build(RELATIVE, use_units=False)
        assert not hasattr(raw, "scaling_lambda"), "without units the profile must not be rescaled"
        print(f"PASS: rescaling independent of the working directory (lambda = {elsewhere.scaling_lambda:.5g}, "
              f"grid mass / desired = {grid_mass / MASS:.4f}); paths, user profile, missing file, no-units case")
    finally:
        os.chdir(start)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

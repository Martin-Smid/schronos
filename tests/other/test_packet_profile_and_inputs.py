"""Check: profile reader and input validation of Packet (schronos/Classes/Wave_Packet_Class.py), N = 16, no evolution.

    1) a profile file with rows in random order gives the same table, the same create_psi_0 field and the same masses
       (Packet.compute_original_soliton_mass, Wave_function.soliton_mass) as the sorted file,
    2) an invalid profile raises ValueError with the file name: duplicate r, negative r, NaN or infinite value, a single
       row; a negative phi is accepted; every file of schronos/solitons/ passes,
    3) momenta or means that are NaN/infinite and h_bar_tilde that is 0, negative or NaN raise InitWaveParamsError
       (tags "momenta", "means", "h_bar_tilde"); the LHO needs one finite positive dx per dimension, finite st_deviations (0 or negative means "use omega")
       and, only when a st_deviation is not positive, a finite positive omega; the Gaussian is not affected by dx and omega,
    4) the profile interpolation against an analytic profile phi(r) = exp(-r^2) tabulated on 4001 points up to r = 6: the
       field on the grid agrees with exp(-|x - mu|^2) within the linear-interpolation bound h^2 / 8 max|phi''|, and
       compute_original_soliton_mass gives (pi / 2)^(3/2),
    5) dtype: momentum_propagator and the Gaussian are complex128, also for grids passed as float32."""

from contextlib import redirect_stdout
from pathlib import Path
from importlib.resources import files
import io
import shutil
import sys
import tempfile
import warnings

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cupy as cp
from schronos.Classes.Wave_function_class import Wave_function
from schronos.Classes.Wave_Packet_Class import Packet
from schronos.Errors.Errors import InitWaveParamsError
from test_wave_packet_fixes import expect, make_packet, make_sim

PROFILES = files("schronos").joinpath("solitons")
PROFILE = str(PROFILES.joinpath("GroundState(1).dat"))
warnings.simplefilter("ignore")


def write_profile(path, rows):
    """Profile file with the columns r, phi, U (U = 0); numbers are written with 17 significant digits."""
    with open(path, "w") as f:
        f.write("#r phi U\n")
        for r, phi in rows:
            f.write(f"{r:.17g} {phi:.17g} 0.0\n")
    return str(path)


def check_1(tmp):
    sim = make_sim()
    lines = [line for line in open(PROFILE) if line.strip() and not line.startswith("#")]
    order = np.random.default_rng(3).permutation(len(lines))
    shuffled = tmp / "shuffled.dat"
    shuffled.write_text("#r phi U\n" + "".join(lines[i] for i in order))
    sorted_file = tmp / "sorted.dat"
    sorted_file.write_text("#r phi U\n" + "".join(lines))
    a, b = make_packet(sim, str(sorted_file)), make_packet(sim, str(shuffled))
    assert np.array_equal(a.read_ground_state_data(str(sorted_file)), b.read_ground_state_data(str(shuffled))), "tables differ"
    assert np.array_equal(a.create_psi_0(), b.create_psi_0()), "fields differ"
    mass = a.compute_original_soliton_mass(str(sorted_file))
    assert mass > 0 and b.compute_original_soliton_mass(str(shuffled)) == mass, "compute_original_soliton_mass differs"
    masses = []
    for path in (sorted_file, shuffled):
        with redirect_stdout(io.StringIO()):
            wf = Wave_function(sim, packet_type=str(path), means=[0] * 3, st_deviations=[0.5] * 3, momenta=[0] * 3,
                               desired_soliton_mass=5.0e7)
        masses.append(wf.soliton_mass)
        assert wf.soliton_mass > 0
    assert masses[0] == masses[1], f"Wave_function.soliton_mass differs: {masses}"


def check_2(tmp):
    sim = make_sim()
    pk = make_packet(sim, PROFILE)
    r = np.linspace(0, 3, 40)
    phi = np.exp(-r ** 2)
    good = list(zip(r, phi))
    cases = {
        "duplicate_r": good[:5] + [good[4]] + good[5:],
        "negative_r": [(-0.5, 1.0)] + good,
        "nan_phi": good[:5] + [(r[5], np.nan)] + good[6:],
        "inf_phi": good[:5] + [(r[5], np.inf)] + good[6:],
        "nan_r": good[:5] + [(np.nan, 1.0)] + good[6:],
        "inf_r": good[:5] + [(np.inf, 1.0)] + good[6:],
        "single_row": good[:1],
    }
    for name, rows in cases.items():
        path = write_profile(tmp / f"{name}.dat", rows)
        expect(ValueError, lambda: pk.read_ground_state_data(path), f"{name}.dat")
        expect(ValueError, lambda: make_packet(sim, path).create_psi_0(), f"{name}.dat")
    negative_phi = write_profile(tmp / "negative_phi.dat", [(x, -p) for x, p in good])
    assert np.all(pk.read_ground_state_data(negative_phi)[:, 1] <= 0)
    assert np.all(np.isfinite(make_packet(sim, negative_phi).create_psi_0()))
    for path in sorted(str(f) for f in PROFILES.iterdir() if f.name.endswith(".dat")):
        table = pk.read_ground_state_data(path)
        assert table.shape[0] >= 2 and np.all(np.diff(table[:, 0]) > 0), path


def check_3(tmp):
    sim = make_sim()
    for bad in (float("nan"), float("inf"), -float("inf")):
        expect(InitWaveParamsError, lambda: make_packet(sim, momenta=[0, bad, 0]), "momenta")
        expect(InitWaveParamsError, lambda: make_packet(sim, means=[0, bad, 0]), "means")
    for bad in (0, -1.0, float("nan"), float("inf")):
        expect(InitWaveParamsError, lambda: make_packet(sim, h_bar_tilde=bad), "h_bar_tilde")
    # LHO: dx always, omega only when a st_deviation is not positive
    for bad in ([0, 1, 1], [-1.0, 1, 1], [float("nan")] * 3, [float("inf")] * 3, [], [1.0, 1.0], [1.0] * 4, 1.0):
        expect(InitWaveParamsError, lambda: make_packet(sim, "LHO", dx=bad).create_psi_0(), "dx")
    for bad in (float("nan"), float("inf"), -float("inf")):    # not finite: an error for the LHO too (0 or negative means "use omega")
        expect(InitWaveParamsError, lambda: make_packet(sim, "LHO", st_deviations=[1.0, bad, 1.0]).create_psi_0(), "st_deviations")
    make_packet(sim, "LHO", st_deviations=[-1.0, 0.0, 1.0], omega=2.0).create_psi_0()        # finite non-positive values stay valid
    for bad in (0, -1.0, float("nan"), float("inf")):
        expect(InitWaveParamsError, lambda: make_packet(sim, "LHO", st_deviations=[0, 0, 0], omega=bad).create_psi_0(), "omega")
        expect(InitWaveParamsError, lambda: make_packet(sim, "LHO", st_deviations=[1.0, 0, 1.0], omega=bad).create_psi_0(), "omega")
        make_packet(sim, "LHO", st_deviations=[1.0] * 3, omega=bad).create_psi_0()         # omega is not used
        make_packet(sim, "gaussian", omega=bad, dx=[0, -1, float("nan")]).create_psi_0()   # neither dx nor omega is used
        make_packet(sim, "blank", omega=bad, dx=[0, -1, float("nan")]).create_psi_0()
    make_packet(sim, "LHO", st_deviations=[0, 0, 0], omega=2.0).create_psi_0()


def check_4(tmp):
    sim = make_sim()
    r = np.linspace(0, 6, 4001)
    path = write_profile(tmp / "gauss.dat", zip(r, np.exp(-r ** 2)))
    mu = [0.3, -0.2, 0.1]
    pk = make_packet(sim, path, means=mu)
    psi = pk.create_psi_0()
    x = [cp.asnumpy(g) for g in sim.grids]
    exact = np.exp(-sum((xi - m) ** 2 for xi, m in zip(x, mu)))
    h = r[1] - r[0]
    bound = h ** 2 / 8 * 2.0 * 1.01                                    # max |phi''| = 2 at r = 0
    error = float(np.abs(psi.real - exact).max())
    assert np.all(psi.imag == 0) and error < bound, f"profile interpolation error {error:.2e}, bound {bound:.2e}"
    assert error > 0.01 * bound, f"error {error:.2e} is suspiciously small, the check does not see the interpolation"
    mass = pk.compute_original_soliton_mass(path)
    exact_mass = (np.pi / 2) ** 1.5
    assert abs(mass / exact_mass - 1) < 1e-6, f"mass {mass} vs {exact_mass}"


def check_5(tmp):
    sim = make_sim()
    grids32 = [cp.asarray(g, dtype=cp.float32) for g in sim.grids]
    pk = make_packet(sim, grids=grids32, means=[0.5, 0, 0], momenta=[3.0, 0, -1.0])
    assert pk.momentum_propagator.dtype == np.complex128
    psi = pk.create_psi_0()
    assert psi.dtype == np.complex128
    x = [cp.asnumpy(g).astype(np.float64) for g in grids32]
    expected = np.exp(1j * (3.0 / sim.h_bar_tilde * x[0] - 1.0 / sim.h_bar_tilde * x[2]))
    assert np.abs(pk.momentum_propagator - expected).max() < 1e-14, "the phase must be computed in float64 from the float32 grid"
    assert make_packet(sim).momentum_propagator.dtype == np.complex128
    assert make_packet(sim, momenta=[0, 0, 0]).momentum_propagator.shape == (16,) * 3


def main():
    tmp = Path(tempfile.mkdtemp())
    failed = []
    try:
        for check in (check_1, check_2, check_3, check_4, check_5):
            try:
                check(tmp)
                print(f"{check.__name__}: ok")
            except Exception as error:
                failed.append(check.__name__)
                print(f"{check.__name__}: FAIL {type(error).__name__}: {str(error)[:200]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not failed, f"failed: {failed}"
    print("PASS: sorted and validated profile reader, input validation, analytic profile interpolation, float64 phase")


if __name__ == "__main__":
    main()

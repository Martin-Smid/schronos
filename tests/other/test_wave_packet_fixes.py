"""Check: fixes in Packet (schronos/Classes/Wave_Packet_Class.py), N = 16, 3D unless stated, evolution only in check 1.

    1) the LHO packet is a NumPy complex128 array (like the other types) of mass 1 and the shape of the Gaussian of the same sigma;
       Wave_vector_class(packet_type="LHO") is constructed and sim.evolution.evolve runs a few steps with it,
    2) means and st_deviations may be NumPy arrays (same field as lists); an empty list raises InitWaveParamsError,
    3) grids=None or a wrong number of grids raises ValueError ("Grids must be provided for each dimension."),
    4) momenta: the default is not a shared object and has dim entries; a wrong length raises InitWaveParamsError (tag "momenta", after means and st_deviations),
    5) a Gaussian needs finite st_deviations > 0 (InitWaveParamsError, tag "st_deviations"); the LHO keeps 0 as "use omega",
    6) profile file: unsorted rows and tab-separated columns are accepted, a single row raises ValueError, an unknown packet_type string raises
       IncorrectPacketTypeError, no data row with 3+ columns -> ValueError, non-numeric value -> ValueError with file and line number,
       a missing file keeps FileNotFoundError, a pathlib.Path works (existing: same field as the str; missing: FileNotFoundError),
       GroundState(1).dat is read as the plain float64 (r, phi) table,
    7) the Gaussian has the documented mass prod_d 1 / (2 sqrt(pi) sigma_d)."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile
import warnings

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_Packet_Class import Packet
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Errors.Errors import IncorrectPacketTypeError, InitWaveParamsError

PROFILE = "schronos/solitons/GroundState(1).dat"
warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)   # interp1d: duplicated last r (float32)


def make_sim(dim=3, N=16, steps=3):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=dim, boundaries=[(-9.6, 9.6)] * dim, N=N, total_time=steps * 0.001, h=0.001, use_sponge=False)


def make_packet(sim, packet_type="gaussian", **kwargs):
    d = sim.dim
    args = dict(packet_type=packet_type, dim=d, grids=sim.grids, dx=sim.dx, h_bar_tilde=sim.h_bar_tilde,
                means=[0] * d, st_deviations=[1.0] * d, momenta=[0] * d)
    args.update(kwargs)
    return Packet(**args)


def expect(error, call, wanted=""):
    try:
        call()
    except error as raised:
        assert wanted in str(raised), f"message must contain '{wanted}': {raised}"
    else:
        raise AssertionError(f"{error.__name__} expected")


def check_1():
    # 1) LHO
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    lho = make_packet(sim, "LHO").create_psi_0()
    assert isinstance(lho, np.ndarray) and lho.dtype == np.complex128 and lho.shape == (16,) * 3, \
        f"LHO must be a NumPy complex128 array, got {type(lho)}"
    gauss = make_packet(sim).create_psi_0()
    ratio = np.abs(lho) / np.abs(gauss)
    assert abs(float(np.sum(np.abs(lho) ** 2)) * dV - 1) < 1e-12, "LHO mass must be 1"
    assert np.abs(ratio / ratio[8, 8, 8] - 1).max() < 1e-12, "LHO must have the shape of the Gaussian of the same sigma"
    with redirect_stdout(io.StringIO()):
        vector = Wave_vector_class(spin=0, simulation=sim, packet_type="LHO", means=[0, 0, 0], st_deviations=[1.0] * 3,
                                   momenta=[0, 0, 0], mass=1, omega=1)
        sim.add_wave_vector(vector)
        sim.initialize_simulation()
        final = sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)       # the test leaves no output behind
    assert np.all(np.isfinite(cp.asnumpy(final[0].psi))), "evolution with an LHO vector must stay finite"


def check_2():
    # 2) NumPy arrays and empty lists
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    sig = [1.0, 1.5, 0.8]
    from_lists = make_packet(sim, means=[1.2, -0.6, 0.0], st_deviations=sig).create_psi_0()
    from_arrays = make_packet(sim, means=np.array([1.2, -0.6, 0.0]), st_deviations=np.array(sig)).create_psi_0()
    assert np.array_equal(from_lists, from_arrays), "NumPy means/st_deviations must give the same field as lists"
    expect(InitWaveParamsError, lambda: make_packet(sim, means=[]).create_psi_0(), "means")
    expect(InitWaveParamsError, lambda: make_packet(sim, st_deviations=[]).create_psi_0(), "st_deviations")
    default = make_packet(sim, means=None, st_deviations=None)
    assert default.means == [0] * 3 and default.st_deviations == [0.1] * 3, "None must give the defaults"


def check_3():
    # 3) grids
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    expect(ValueError, lambda: make_packet(sim, grids=None), "Grids must be provided for each dimension.")
    expect(ValueError, lambda: make_packet(sim, grids=sim.grids[:2]), "Grids must be provided for each dimension.")


def check_4():
    # 4) momenta
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    with_default = Packet(dim=3, grids=sim.grids, dx=sim.dx, h_bar_tilde=sim.h_bar_tilde, means=[0] * 3, st_deviations=[1.0] * 3)
    other = Packet(dim=3, grids=sim.grids, dx=sim.dx, h_bar_tilde=sim.h_bar_tilde, means=[0] * 3, st_deviations=[1.0] * 3)
    assert with_default.momenta == [0, 0, 0], f"default momenta must have dim entries, got {with_default.momenta}"
    assert with_default.momenta is not other.momenta, "the default momenta must not be a shared object"
    for bad in ([0], [0, 0], [0, 0, 0, 0]):
        expect(InitWaveParamsError, lambda: make_packet(sim, momenta=bad), "momenta")
    expect(InitWaveParamsError, lambda: make_packet(sim, means=[0], momenta=[0]), "means")        # means are reported first


def check_5():
    # 5) Gaussian standard deviation
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    for bad in (0, -1.0, float("nan"), float("inf")):
        expect(InitWaveParamsError, lambda: make_packet(sim, st_deviations=[1.0, bad, 1.0]).create_psi_0(), "st_deviations")
    lho0 = make_packet(sim, "LHO", st_deviations=[0, 0, 0], omega=1).create_psi_0()
    assert abs(float(np.sum(np.abs(lho0) ** 2)) * dV - 1) < 1e-12, "LHO with st_deviations 0 uses omega and keeps mass 1"


def check_6():
    # 6) profile file
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    tmp = Path(tempfile.mkdtemp())
    try:
        comments = tmp / "comments.dat"
        comments.write_text("# r phi U\n# nothing else\n")
        two_cols = tmp / "two_cols.dat"
        two_cols.write_text("# r phi\n0.0 1.0\n1.0 0.5\n")
        bad_value = tmp / "bad_value.dat"
        bad_value.write_text("# r phi U\n0.0 1.0 -4.0\n1.0 abc -3.0\n")
        pk = make_packet(sim, PROFILE)
        for path in (comments, two_cols):
            expect(ValueError, lambda: make_packet(sim, str(path)).create_psi_0(),
                   f"no data rows with at least 3 columns in '{path}'")
            expect(ValueError, lambda: pk.read_ground_state_data(str(path)), "no data rows with at least 3 columns")
        expect(ValueError, lambda: pk.read_ground_state_data(str(bad_value)), "line 3")
        expect(ValueError, lambda: pk.read_ground_state_data(str(bad_value)), "bad_value.dat")
        expect(FileNotFoundError, lambda: pk.read_ground_state_data(str(tmp / "missing.dat")))
        expect(FileNotFoundError, lambda: make_packet(sim, str(tmp / "missing.dat")).create_psi_0())
        expect(FileNotFoundError, lambda: make_packet(sim, tmp / "missing.dat").create_psi_0())
        expect(FileNotFoundError, lambda: make_packet(sim, tmp / "missing_no_extension").create_psi_0())

        for name, text in (("unsorted.dat", "# r phi U\n1.0 0.5 -3.0\n0.0 1.0 -4.0\n2.0 0.1 -2.0\n"),
                           ("tabs.dat", "0.0\t1.0\t-4.0\n1.0\t0.5\t-3.0\n3.0\t0.0\t-1.0\n")):
            accepted = tmp / name
            accepted.write_text(text)
            field = make_packet(sim, str(accepted)).create_psi_0()          # no error
            assert np.all(np.isfinite(field)), f"{name} must give a finite field"
        single = tmp / "single_row.dat"
        single.write_text("0.0 1.0 -4.0")
        expect(ValueError, lambda: make_packet(sim, str(single)).create_psi_0(), "single_row.dat")
        expect(IncorrectPacketTypeError, lambda: make_packet(sim, "no_such_type").create_psi_0(), "no_such_type")

        as_str = make_packet(sim, PROFILE).create_psi_0()
        as_path = make_packet(sim, Path(PROFILE)).create_psi_0()
        assert np.array_equal(as_str, as_path), "pathlib.Path of an existing file must give the same field as the str"
        assert np.any(as_str != 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    plain = np.array([[float(v) for v in line.split()[:2]] for line in open(PROFILE) if len(line.split()) >= 3 and not line.strip().startswith("#")],
                     dtype=np.float64)
    table = pk.read_ground_state_data(PROFILE)
    assert table.dtype == np.float64 and np.array_equal(table, plain), "the profile table must be the plain float64 (r, phi) table"


def check_7():
    # 7) Gaussian mass
    sim = make_sim()
    dV = float(np.prod(sim.dx))

    for dim, N in ((1, 64), (2, 64), (3, 32)):
        s = make_sim(dim=dim, N=N)
        sg = [1.0, 1.5, 0.8][:dim]
        psi = make_packet(s, st_deviations=sg).create_psi_0()
        exact = np.prod([1 / (2 * np.sqrt(np.pi) * v) for v in sg])
        mass = float(np.sum(np.abs(psi) ** 2) * np.prod(s.dx))
        assert abs(mass / exact - 1) < 1e-6, f"dim {dim}: Gaussian mass {mass} vs {exact}"


def check_8():
    """The momentum factor is complex128 (float64 phase) and the profile table is float64: no duplicated r, no interp1d warning."""
    sim = make_sim()
    p = 5.0
    pk = make_packet(sim, momenta=[p, 0.0, -2.0])
    factor = pk.momentum_propagator
    x, y, z = (cp.asnumpy(g) for g in sim.grids)
    exact = np.exp(1j * (p / sim.h_bar_tilde * x + 0.0 * y - 2.0 / sim.h_bar_tilde * z))
    assert factor.dtype == np.complex128, factor.dtype
    assert np.abs(factor - exact).max() < 1e-14, np.abs(factor - exact).max()
    assert np.all(make_packet(sim).momentum_propagator == 1)
    pf = make_packet(sim, PROFILE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = pf.read_ground_state_data(PROFILE)
        pf.create_psi_0()
    assert table.dtype == np.float64, table.dtype
    assert np.all(np.diff(table[:, 0]) > 0), "r must be strictly increasing in float64"
    assert not [w for w in caught if "divide by zero" in str(w.message)], "no interp1d warning is expected"
    ref = np.loadtxt(PROFILE)
    mass = np.trapz(4 * np.pi * ref[:, 0] ** 2 * ref[:, 1] ** 2, ref[:, 0]) * sim.h_bar_tilde ** 2 / sim.G
    from schronos.Classes.Wave_function_class import Wave_function
    with redirect_stdout(io.StringIO()):
        wf = Wave_function(sim, packet_type=PROFILE, means=[0] * 3, st_deviations=[0.5] * 3, momenta=[0] * 3, desired_soliton_mass=5.0e7)
    assert abs(wf.soliton_mass / mass - 1) < 1e-12, (wf.soliton_mass, mass)


def main():
    failed = []
    for check in (check_1, check_2, check_3, check_4, check_5, check_6, check_7, check_8):
        try:
            check()
            print(f"{check.__name__}: ok")
        except Exception as error:
            failed.append(check.__name__)
            print(f"{check.__name__}: FAIL {type(error).__name__}: {str(error)[:150]}")
    assert not failed, f"failed: {failed}"
    print("PASS: Packet input checks, LHO as a NumPy array, profile reader")


if __name__ == "__main__":
    main()

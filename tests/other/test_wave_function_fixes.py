"""Check: fixes in Wave_function (schronos/Classes/Wave_function_class.py), N = 16 (the radius check N = 64), no evolution.

    1) calculate_soliton_mass_radius works with a CuPy psi and gives the NumPy value,
    2) softcopy_psi copies st_deviations (run_config.json reads it with getattr),
    3) the constructor prints nothing (only the 'Warning: Could not rescale' line may appear),
    4) the dead methods are gone, calculate_soliton_mass exists and the misspelt name stays as an alias,
    5) the mutable defaults are None: dim 1 keeps the old defaults, dim 3 still raises InitWaveParamsError (means),
       momenta of a wrong length raises InitWaveParamsError with the tag 'momenta',
    6) soliton_radius and soliton_mass_radius are the radii on the grid (psi is already rescaled, no extra 1 / lambda):
       the radius is the first cell with density <= max/2, within one cell of r_half(file) / lambda,
    7) a profile file in dim != 3 gives a warning (the spherical formula is 3D),
    8) the three soliton numbers are computed with one sort and equal (==) the values of the plain per-method formulas
       (gaussian, blank, soliton 5e7 and 1e8; N = 32 and 64; dim 3 and 2); the constructor prints nothing,
    9) calculate_soliton_mass_radius: mass_fraction must be in (0, 1] (ValueError), None for a zero or non-finite mass,
    10) a failing profile scaling raises SolitonScalingError (desired mass not finite or <= 0, profile mass not finite or
        <= 0, non-finite psi after the scaling); use_units=False with a profile file scales nothing and raises nothing."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import sys
import warnings

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function
from schronos.Errors.Errors import InitWaveParamsError, SolitonScalingError

PROFILE = "schronos/solitons/GroundState(1).dat"
R_HALF_FILE = 0.690076          # radius where phi = 1/sqrt(2) in the profile file


def make_sim(dim=3, N=16, half=9.6):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=dim, boundaries=[(-half, half)] * dim, N=N, total_time=0.01, h=0.001, use_sponge=False)


def make_wf(sim, **kwargs):
    d = sim.dim
    args = dict(packet_type=PROFILE, means=[0] * d, st_deviations=[0.5] * d, momenta=[0] * d, mass=1, omega=1,
                desired_soliton_mass=5.0e7)
    args.update(kwargs)
    return Wave_function(sim, **args)


def expect(error, call, wanted=""):
    try:
        call()
    except error as raised:
        assert wanted in str(raised), f"message must contain '{wanted}': {raised}"
    else:
        raise AssertionError(f"{error.__name__} expected")


def first_cell_below_half(wf):
    density = np.abs(wf.psi) ** 2
    r = np.sqrt(sum((cp.asnumpy(g) - m) ** 2 for g, m in zip(wf.grids, wf.means)))
    return r[density <= density.max() / 2.0].min()


def main():
    sim = make_sim()

    # 1) CuPy psi
    with redirect_stdout(io.StringIO()):
        wf = make_wf(sim, packet_type="gaussian")
    ref = wf.calculate_soliton_mass_radius()
    wf.psi = cp.asarray(wf.psi)
    assert wf.calculate_soliton_mass_radius() == ref, "CuPy psi must give the NumPy value"

    # 2) st_deviations in the copy
    clone = wf.softcopy_psi(wf.psi)
    assert getattr(clone, "st_deviations", None) == wf.st_deviations == [0.5] * 3 or clone.st_deviations == wf.st_deviations, \
        "softcopy_psi must copy st_deviations"

    # 3) silent constructor
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        wf = make_wf(sim)
    assert buffer.getvalue() == "", f"constructor printed: {buffer.getvalue()!r}"

    # 4) methods
    for dead in ("_dealias_initial_psi", "rescale_psi_to_phys_units"):
        assert not hasattr(Wave_function, dead), f"{dead} must be removed"
    assert Wave_function.calculate_soliton_mass is not None
    assert wf.calculate_soliton_mass() == wf.calclulate_soliton_mass()

    # 5) defaults and momenta validation
    sim1 = make_sim(dim=1)
    with redirect_stdout(io.StringIO()):
        wf1 = Wave_function(sim1, packet_type="gaussian")
    assert wf1.means == [0] and wf1.momenta == [0] and wf1.st_deviations == [0.1]
    expect(InitWaveParamsError, lambda: Wave_function(sim, packet_type="gaussian"), "means")
    expect(InitWaveParamsError, lambda: Wave_function(sim, packet_type="gaussian", means=[0] * 3, st_deviations=[0.5] * 3,
                                                      momenta=[0, 0]), "momenta")

    # 6) radii are the radii on the grid
    sim64 = make_sim(N=64, half=4.8)                    # L = 9.6, dx = 0.15
    for mass in (5.0e7, 1.0e8):
        with redirect_stdout(io.StringIO()):
            wf = make_wf(sim64, desired_soliton_mass=mass)
        expected = first_cell_below_half(wf)
        assert abs(wf.soliton_radius - expected) < 1e-12, f"M={mass}: soliton_radius {wf.soliton_radius} vs grid {expected}"
        assert abs(wf.soliton_radius - R_HALF_FILE / wf.scaling_lambda) <= wf.dx[0], \
            f"M={mass}: {wf.soliton_radius} vs r_half/lambda {R_HALF_FILE / wf.scaling_lambda}"
        density = np.abs(wf.psi) ** 2
        r = np.sqrt(sum((cp.asnumpy(g) - m) ** 2 for g, m in zip(wf.grids, wf.means)))
        order = np.argsort(r.ravel(), kind="stable")
        cumulative = np.cumsum(density.ravel()[order])
        idx = np.argmax(cumulative >= 0.5 * cumulative[-1])
        assert abs(wf.soliton_mass_radius - r.ravel()[order][idx]) < 1e-12, "soliton_mass_radius must be the grid radius"

    # 7) 3D formula in other dimensions
    sim2 = make_sim(dim=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with redirect_stdout(io.StringIO()):
            make_wf(sim2)
    assert any("desired_soliton_mass" in str(w.message) for w in caught), "a warning about the 3D formula is expected"
    check_merged_diagnostics()
    check_mass_fraction()
    check_scaling_errors()
    print("PASS: CuPy radius, st_deviations copied, silent constructor, dead methods removed, None defaults, momenta check, "
          "grid radii, dim != 3 warning, one sort and exact soliton numbers, mass_fraction, SolitonScalingError")


def reference_diagnostics(wf):
    """The plain formulas (one sort per number), the reference for the merged computation."""
    density = np.abs(wf.psi) ** 2
    grids = [cp.asnumpy(g) for g in wf.grids]
    r = np.zeros_like(grids[0])
    for d in range(wf.dim):
        r += (grids[d] - wf.means[d]) ** 2
    r = np.sqrt(r)
    order = np.argsort(r.flatten())
    r_sorted, dens = r.flatten()[order], density.flatten()[order]
    dv = np.prod(wf.dx)
    radius = next((rv for rv, dv_ in zip(r_sorted, dens) if dv_ <= density.max() / 2.0), None)
    cumulative = np.cumsum(dens * dv)
    mass_radius = r_sorted[np.argmax(cumulative >= cumulative[-1] * 0.5)]
    below = np.where(dens < dens[0] * 1e-3)[0]
    core = np.sum(dens[: below[0] if below.size else len(dens)]) * dv
    return radius, mass_radius, core


def check_merged_diagnostics():
    import schronos.Classes.Wave_function_class as module
    assert hasattr(Wave_function, "_soliton_diagnostics")
    for dim in (3, 2):
        for N, half in ((32, 9.6), (64, 4.8)):
            sim = make_sim(dim=dim, N=N, half=half)
            for ptype, mass in (("gaussian", 1e6), ("blank", 1e6), (PROFILE, 5.0e7), (PROFILE, 1.0e8)):
                counter = {"n": 0}
                original = np.argsort

                def counted(*a, **k):
                    if np.size(a[0]) == N ** dim:               # sorts of all cells (scipy sorts the short profile table)
                        counter["n"] += 1
                    return original(*a, **k)

                np.argsort = counted
                buffer = io.StringIO()
                try:
                    with redirect_stdout(buffer), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        wf = make_wf(sim, packet_type=ptype, desired_soliton_mass=mass)
                finally:
                    np.argsort = original
                label = f"dim {dim} N {N} {ptype} {mass:g}"
                assert buffer.getvalue() == "", f"{label}: printed {buffer.getvalue()!r}"
                assert counter["n"] == 1, f"{label}: {counter['n']} sorts"
                radius, mass_radius, core = reference_diagnostics(wf)
                assert wf.soliton_radius == radius, label
                assert wf.soliton_mass_radius == (None if ptype == "blank" else mass_radius), label
                assert wf.soliton_dynamic_mass == core, label
                assert wf.calculate_soliton_radius() == radius and wf.calculate_dynamic_core_mass() == core, label


def check_mass_fraction():
    sim = make_sim()
    with redirect_stdout(io.StringIO()):
        wf = make_wf(sim, packet_type="gaussian")
        blank = make_wf(sim, packet_type="blank")
    for bad in (0, 0.0, -0.1, 1.5, float("nan"), float("inf")):
        expect(ValueError, lambda: wf.calculate_soliton_mass_radius(bad), "mass_fraction")
    assert wf.calculate_soliton_mass_radius(1.0) is not None and wf.calculate_soliton_mass_radius() == wf.soliton_mass_radius
    assert blank.soliton_mass_radius is None and blank.calculate_soliton_mass_radius() is None
    wf.psi = np.array(wf.psi)
    wf.psi.flat[0] = np.inf
    assert wf.calculate_soliton_mass_radius() is None, "an infinite mass gives None"


def check_scaling_errors():
    sim = make_sim()
    for bad in (0, -1, float("nan"), float("inf")):
        expect(SolitonScalingError, lambda: make_wf(sim, desired_soliton_mass=bad), "desired_soliton_mass")
    original = Wave_function.calculate_soliton_mass_from_spherical_data
    try:
        for bad in (0.0, -3.0, float("nan"), float("inf")):
            Wave_function.calculate_soliton_mass_from_spherical_data = lambda self, bad=bad: bad
            expect(SolitonScalingError, lambda: make_wf(sim), "profile")
    finally:
        Wave_function.calculate_soliton_mass_from_spherical_data = original
    rescale = Wave_function._rescale_psi_to_new_scale_based_on_mass
    try:
        Wave_function._rescale_psi_to_new_scale_based_on_mass = lambda self: np.full(self.grids[0].shape, np.nan, complex)
        expect(SolitonScalingError, lambda: make_wf(sim), "finite")
    finally:
        Wave_function._rescale_psi_to_new_scale_based_on_mass = rescale
    with redirect_stdout(io.StringIO()):
        wf = make_wf(sim)
    assert np.all(np.isfinite(wf.psi)) and wf.scaling_lambda > 0
    with redirect_stdout(io.StringIO()):
        sim_plain = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=0.01, h=0.001, use_sponge=False,
                                     use_units=False)
        wf = make_wf(sim_plain, desired_soliton_mass=0)
    assert not hasattr(wf, "scaling_lambda") and not hasattr(wf, "soliton_mass"), "use_units=False scales nothing"


if __name__ == "__main__":
    main()

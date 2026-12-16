"""Check: Fluid.__init__ copies its input arrays and validates its parameters.

    1) One CuPy array passed as vx = vy = vz must not be shared by the gas: a kick in x changes only vx, and the user's array stays
       untouched (cp.asarray used to alias it).
    2) Invalid parameters raise ValueError instead of producing NaN later; rho together with total_mass, or v together with
       vx / vy / vz, is ambiguous and raises ValueError too.
    3) Simulation_Class._get_first_gas_system picks an Fluid by type, not by a class name that ends with "gas".
    4) Fluid.compute_rotation_curve has the same leading arguments as NBody.compute_rotation_curve (mass_weighted last).
    5) Non-finite initial velocities raise ValueError; free_fall_estimate rejects non-positive or non-finite inputs."""

from contextlib import redirect_stdout
from pathlib import Path
import inspect
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Nbody_classes.Fluid import Fluid, free_fall_estimate
from schronos.Classes.Simulation_Class import Simulation_Class

N = 8


def make_sim():
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(0.0, 1.0)] * 3, N=N, total_time=1.0, h=1e-3, use_gravity=False, use_units=False,
                                use_sponge=False, self_int=False, save_max_vals=False, m_s=2.5e-22)


def check_input_copy(sim):
    shape = (N,) * 3
    rho = cp.ones(shape)
    shared = cp.zeros(shape)
    gas = Fluid(simulation=sim, rho=rho, vx=shared, vy=shared, vz=shared)
    gas._gravity_kick(cp.full(shape, 0.5), cp.zeros(shape), cp.zeros(shape), 1.0)
    assert float(cp.abs(gas.vy).max()) == 0.0 and float(cp.abs(gas.vz).max()) == 0.0, "a kick in x leaked into vy / vz"
    assert float(gas.vx.max()) == 0.5
    assert float(cp.abs(shared).max()) == 0.0, "the user's velocity array was modified"
    assert float(rho.max()) == 1.0

    comps = [cp.zeros(shape) for _ in range(3)]
    gas = Fluid(simulation=sim, rho=rho, v=comps)
    gas._gravity_kick(cp.full(shape, 0.5), cp.zeros(shape), cp.zeros(shape), 1.0)
    assert float(cp.abs(comps[0]).max()) == 0.0, "v[0] of the user was modified"
    gas.rho[...] = 7.0
    assert float(rho.max()) == 1.0, "the density array of the user is aliased"
    print("PASS: input arrays are copied (no aliasing between vx, vy, vz or with the caller)")


def expect_value_error(sim, label, **kwargs):
    args = dict(simulation=sim, rho=cp.ones((N,) * 3))
    args.update(kwargs)
    try:
        Fluid(**args)
    except ValueError:
        return
    raise AssertionError(f"{label}: ValueError expected")


def check_validation(sim):
    shape = (N,) * 3
    bad_rho = cp.ones(shape)
    bad_rho[0, 0, 0] = 0.0
    nan_rho = cp.ones(shape)
    nan_rho[0, 0, 0] = cp.nan
    inf_rho = cp.ones(shape)
    inf_rho[0, 0, 0] = cp.inf
    neg_rho = -cp.ones(shape)
    for label, kwargs in {
        "rho = 0": dict(rho=bad_rho), "rho < 0": dict(rho=neg_rho), "rho nan": dict(rho=nan_rho), "rho inf": dict(rho=inf_rho),
        "gamma = 1": dict(gamma=1.0), "gamma < 1": dict(gamma=0.5),
        "cfl = 0": dict(cfl=0.0), "cfl < 0": dict(cfl=-0.1), "cfl > 1": dict(cfl=1.5),
        "cs < 0": dict(cs=-1.0), "tcool = 0": dict(tcool=0.0), "tcool < 0": dict(tcool=-1.0),
        "rho_floor = 0": dict(rho_floor=0.0), "rho_floor < 0": dict(rho_floor=-1e-12),
        "e_floor < 0": dict(e_floor=-1e-10), "max_substeps = 0": dict(max_substeps=0),
        "rho and total_mass": dict(total_mass=1.0),
        "v and vx": dict(v=[cp.zeros(shape)] * 3, vx=cp.zeros(shape)),
    }.items():
        expect_value_error(sim, label, **kwargs)
    Fluid(simulation=sim, rho=cp.ones(shape), tcool=None, e_floor=0.0, cfl=1.0)      # accepted: boundary values in use
    print("PASS: invalid constructor parameters raise ValueError")


def check_first_gas_by_type(sim):
    class FakeGas:                                       # ends with "gas" but is not an Fluid
        pass

    class Imposter(FakeGas):
        pass

    Imposter.__name__ = "ImposterGas"
    gas = Fluid(simulation=sim, rho=cp.ones((N,) * 3))
    sim.baryonic_matter = [Imposter(), gas]
    assert sim._get_first_gas_system() is gas, "a class named ...Gas was taken for a gas system"
    sim.baryonic_matter = []
    print("PASS: _get_first_gas_system selects by isinstance(Fluid)")


def check_rotation_signature():
    gas_names = list(inspect.signature(Fluid.compute_rotation_curve).parameters)
    nbody_names = list(inspect.signature(NBody.compute_rotation_curve).parameters)
    assert gas_names == nbody_names + ["mass_weighted"], (gas_names, nbody_names)
    print("PASS: compute_rotation_curve argument order matches NBody (mass_weighted last):", gas_names)


def check_velocity_and_free_fall_inputs(sim):
    shape = (N,) * 3
    for value in (cp.nan, cp.inf):
        bad = cp.zeros(shape)
        bad[1, 1, 1] = value
        expect_value_error(sim, f"vx {value}", vx=bad)
        comps = [cp.zeros(shape), bad, cp.zeros(shape)]
        try:
            Fluid(simulation=sim, rho=cp.ones(shape), v=comps)
        except ValueError as error:
            assert "v[1]" in str(error), error
        else:
            raise AssertionError(f"v[1] {value}: ValueError expected")
    for label, kwargs in {"mass = 0": dict(mass=0.0), "radius < 0": dict(radius=-1.0), "G = 0": dict(G=0.0), "mass nan": dict(mass=float("nan")),
                          "radius inf": dict(radius=float("inf")), "G inf": dict(G=float("inf")),
                          "steps_per_t_ff = 0": dict(steps_per_t_ff=0), "steps_per_t_ff = 1.5": dict(steps_per_t_ff=1.5)}.items():
        args = dict(mass=1.0e11, radius=5.0, G=1.0, print_summary=False)
        args.update(kwargs)
        try:
            free_fall_estimate(**args)
        except ValueError:
            continue
        raise AssertionError(f"free_fall_estimate {label}: ValueError expected")
    free_fall_estimate(1.0e11, 5.0, print_summary=False)                  # valid input, default G
    print("PASS: non-finite velocities and invalid free_fall_estimate inputs raise ValueError")


def main():
    sim = make_sim()
    check_input_copy(sim)
    check_validation(sim)
    check_first_gas_by_type(sim)
    check_rotation_signature()
    check_velocity_and_free_fall_inputs(sim)


if __name__ == "__main__":
    main()

"""Test: MUSCL reconstructs the primitive variables (rho, v, P), so cold supersonic flow does not make the energy floor inject energy.

A periodic 1D box, rho = 1, v = V0 sin(2 pi x) with V0 = 30 and P = 1e-4 (Mach number ~ 1e3), no gravity, 400 CFL substeps (past the
steepening of the compression). The conservative update keeps the total energy to rounding, so any rise of sum(E) comes from the floors
(cells whose E - m^2 / (2 rho) the update left below rho * e_floor are put back to the floor).
    reconstruction of E and m with independent limiters (old):  sum(E) rose by 1.12e-2 of its initial value,
    reconstruction of rho, v, P (new):                          5.8e-3.
Checks: the rise is below MAX_ENERGY_RISE (between the two), mass is conserved to rounding, no NaN; in every step the density
and the cell internal energy E - m^2 / (2 rho) (so the cell pressure) stay non-negative; the Sod L1 errors (test_gas_sod_shock_tube)
are not worse than those of the old reconstruction (9.623e-3 at N = 200, 5.277e-3 at N = 400)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

TESTS_GAS = Path(__file__).resolve().parent
if str(TESTS_GAS) not in sys.path:
    sys.path.insert(0, str(TESTS_GAS))

import test_gas_sod_shock_tube as sod
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Simulation_Class import Simulation_Class

N = 128
V0 = 30.0
PRESSURE = 1.0e-4
GAMMA = 5.0 / 3.0
STEPS = 400
MAX_ENERGY_RISE = 8.0e-3        # of sum(E); old reconstruction 1.12e-2, primitive reconstruction 5.8e-3

OLD_SOD_200 = 9.623e-3          # Sod L1(rho) with the old (E, m) reconstruction
OLD_SOD_400 = 5.277e-3


def energy_rise(gas_class=Fluid):
    """Relative rise of the total energy, relative mass change and the minima of rho and of the cell internal energy."""
    sim = Simulation_Class(dim=1, boundaries=[(0.0, 1.0)], N=N, total_time=1.0, h=1e-3, use_gravity=False, use_units=False,
                           use_sponge=False, self_int=False, save_max_vals=False)
    x = (np.arange(N) + 0.5) / N
    rho = np.ones(N)
    v = V0 * np.sin(2 * np.pi * x)
    zeros = np.zeros(N)
    gas = gas_class(simulation=sim, rho=rho, vx=v, vy=zeros, vz=zeros, cs=1.0, gamma=GAMMA, cfl=0.4, name="cold",
                    rho_floor=1e-12, e_floor=1e-12, max_substeps=10 ** 6)
    gas.E = cp.asarray(PRESSURE / (GAMMA - 1.0) + 0.5 * rho * v ** 2)
    E0, M0 = float(gas.E.sum()), float(gas.rho.sum())
    no_force = (cp.zeros(N),) * 3
    rho_min = e_int_min = float("inf")
    for _ in range(STEPS):
        gas.drift(gas._compute_cfl_timestep(), no_force)
        rho_min = min(rho_min, float(gas.rho.min()))
        e_int_min = min(e_int_min, float((gas.E - 0.5 * gas.rho * sum(v * v for v in gas.vel)).min()))
    assert bool(cp.all(cp.isfinite(gas.E))) and bool(cp.all(cp.isfinite(gas.rho))), "NaN or inf in the gas state"
    return (float(gas.E.sum()) - E0) / E0, abs(float(gas.rho.sum()) - M0) / M0, rho_min, e_int_min


def main():
    rise, mass, rho_min, e_int_min = energy_rise()
    print(f"cold compression: relative rise of the total energy {rise:.3e} (limit {MAX_ENERGY_RISE:.1e}), mass change {mass:.1e}")
    print(f"minimum density {rho_min:.3e}, minimum cell internal energy {e_int_min:.3e}")
    assert mass < 1e-12, "mass is not conserved"
    assert rho_min > 0.0 and e_int_min >= 0.0, "negative density or cell internal energy (pressure) during the run"
    assert rise < MAX_ENERGY_RISE, f"the floors inject {rise:.3e} of the energy: the reconstruction is not in primitive variables"
    err200, _, _, _ = sod.l1_error(200)
    err400, _, _, _ = sod.l1_error(400)
    print(f"Sod L1(rho): N=200 {err200:.3e} (old {OLD_SOD_200:.3e}), N=400 {err400:.3e} (old {OLD_SOD_400:.3e})")
    assert err200 <= OLD_SOD_200 and err400 <= OLD_SOD_400, "Sod error is worse than with the old reconstruction"
    print("PASS: primitive reconstruction injects less energy through the floors in a cold supersonic flow")


if __name__ == "__main__":
    main()

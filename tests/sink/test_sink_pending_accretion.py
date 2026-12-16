"""Test: particle capture, gas accretion and merging keep the compensated pairs (mass + pending, velocity + pending) consistent.

The exact quantity of a sink is mass_bh + mass_bh_pending, mass_res + mass_res_pending and velocities + velocity_pending (see _credit).
accrete_from_baryons and accrete_from_gas used to add the mass to mass_res with a plain sum (the rounding was lost) and to compute the
new velocity from `velocities` alone (velocity_pending stayed unchanged, so the represented momentum did not follow the accretion
equation); merge_close_sinks added the two mass_bh values with a plain sum and dropped the rounding remainder.

 1 particle capture: the exact reservoir pair gains exactly the captured mass; the exact momentum (sink pair + particles) is conserved
 2 gas accretion: the same for the mass given back by accrete_from_gas, and for the momentum of sink pair + gas
 3 merging: the exact BH and reservoir pairs add exactly; the exact momentum is conserved"""

from fractions import Fraction
from pathlib import Path
import io
import sys
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

TOL = Fraction(1, 10 ** 15)          # absolute, Msun: a plain sum at 3e9 Msun loses up to 2.4e-7


def make_sim(box=5.0, n=16):
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-box, box)] * 3, N=n, total_time=0.01, h=1e-3, use_sponge=False)


def pair(sink, name):
    return [Fraction(float(a)) + Fraction(float(b)) for a, b in zip(cp.asnumpy(getattr(sink, name)),
                                                                     cp.asnumpy(getattr(sink, name + "_pending")))]


def total_mass(sink):
    return sum(pair(sink, "mass_bh")) + sum(pair(sink, "mass_res"))


def momentum(sink):
    """Exact momentum of the sink pairs: sum (mass_bh + mass_res + pendings) * (v + v_pending), as Fractions."""
    mass = [a + b for a, b in zip(pair(sink, "mass_bh"), pair(sink, "mass_res"))]
    v = cp.asnumpy(sink.velocities)
    vp = cp.asnumpy(sink.velocity_pending)
    return [sum(m * (Fraction(float(v[i, d])) + Fraction(float(vp[i, d]))) for i, m in enumerate(mass)) for d in range(3)]


def make_sink(sim, n=1, positions=((0.3, -0.2, 0.1),), velocities=((1.0, 2.0, 3.0),)):
    sink = SinkNBody(sim, n, [3.0e9 + 0.1] * n, [list(p) for p in positions], [list(v) for v in velocities])
    sink.mass_res = cp.full(n, 3.0e9 + 0.3)
    sink.masses = sink.mass_bh + sink.mass_res
    sink.mass_bh_pending = cp.full(n, 1.0e-7)
    sink.mass_res_pending = cp.full(n, -2.0e-7)
    sink.velocity_pending = cp.full((n, 3), 1.0e-3)       # far above the physical size of a pending part: makes an ignored pending visible
    return sink


def rel(a, b):
    return max(abs(float(x - y)) for x, y in zip(a, b)) / max(abs(float(y)) for y in b)


def check_particles():
    sim = make_sim()
    sink = make_sink(sim)
    parts = Baryons(sim, 20, 20 * 0.123456789, init_profile="uniform")
    rng = np.random.default_rng(1)
    parts.positions = cp.asarray(np.array([0.3, -0.2, 0.1]) + rng.uniform(-0.3, 0.3, (20, 3)))
    parts.velocities = cp.asarray(np.array([1.0, 2.0, 3.0]) + rng.normal(scale=0.05, size=(20, 3)))
    parts.invalidate_density_cache()
    m_p = parts.m_particle
    p_part_before = [Fraction(m_p) * sum(Fraction(float(x)) for x in cp.asnumpy(parts.velocities[:, d])) for d in range(3)]
    m0, p0 = total_mass(sink), momentum(sink)
    n = sink.accrete_from_baryons([parts])
    assert n == 20, f"expected 20 captured, got {n}"
    gained = total_mass(sink) - m0
    assert abs(gained - Fraction(m_p) * n) < TOL * 100 + Fraction(1, 10 ** 12) * 0, f"particle mass gain differs from the captured mass: {float(gained - Fraction(m_p) * n):.3e}"
    p1 = momentum(sink)
    err = rel([a + b for a, b in zip(p0, p_part_before)], p1)
    assert err < 1e-13, f"momentum (sink pairs + particles) not conserved: {err:.2e}"
    print(f"particles: exact mass error {float(gained - Fraction(m_p) * n):.2e} Msun, momentum error {err:.2e}")


def check_gas():
    sim = make_sim(box=10.0)
    shape = (16,) * 3
    v = (2.0, -1.0, 0.5)
    gas = Fluid(simulation=sim, rho=1.0e3 * cp.ones(shape), vx=v[0] * cp.ones(shape), vy=v[1] * cp.ones(shape),
                   vz=v[2] * cp.ones(shape), cs=10.0)
    sink = make_sink(sim, positions=((0.3, -0.2, 0.1),), velocities=((0.5, 0.0, 0.0),))
    m0, p0 = total_mass(sink), momentum(sink)
    dm = sink.accrete_from_gas(gas, 1.0e-6, sound_speed=10.0)
    assert dm > 0.0
    gained = total_mass(sink) - m0
    assert abs(gained - Fraction(dm)) < TOL * 100, f"gas mass gain differs from the returned mass: {float(gained - Fraction(dm)):.3e}"
    p1 = momentum(sink)
    dp = [Fraction(dm) * Fraction(c) for c in v]
    err = rel([a + b for a, b in zip(p0, dp)], p1)
    assert err < 1e-13, f"momentum (sink pairs + gas) not conserved: {err:.2e}"
    print(f"gas: exact mass error {float(gained - Fraction(dm)):.2e} Msun, momentum error {err:.2e}")


def check_merge():
    sim = make_sim()
    sink = make_sink(sim, n=2, positions=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)), velocities=((1.0, 0.5, 0.0), (-2.0, 0.1, 0.3)))
    sink.mass_bh = cp.asarray([3.0e9 + 0.1, 3.0e9 + 0.3])
    sink.mass_res = cp.asarray([3.0e9 + 0.7, 3.0e9 + 0.9])
    sink.masses = sink.mass_bh + sink.mass_res
    m0, p0 = total_mass(sink), momentum(sink)
    n, _ = sink.merge_close_sinks(r_merge=1.0, bound_check=False)
    assert n == 1 and sink.N == 1
    err_m = abs(total_mass(sink) - m0)
    assert err_m < TOL * 100, f"merge changed the exact mass by {float(err_m):.3e}"
    err = rel(p0, momentum(sink))
    assert err < 1e-13, f"merge momentum error {err:.2e}"
    print(f"merge: exact mass error {float(err_m):.2e} Msun, momentum error {err:.2e}")

def check_small_pending():
    sim = make_sim()
    sink = SinkNBody(sim, 2, [1e9, 1e9], [[0.0, 0, 0], [0.1, 0, 0]], [[1.0, 0, 0]] * 2)
    sink.velocity_pending[:, 0] = 2.0 ** -54
    before = momentum(sink)
    sink.merge_close_sinks(r_merge=1.0, bound_check=False)
    assert momentum(sink) == before, "merge dropped sub-ULP momentum"

    sink = SinkNBody(sim, 2, [1e9, 1e9], [[0.0, 0, 0], [-4.375] * 3], [[1.0, 0, 0]] * 2)
    sink.velocity_pending[:, 0] = 2.0 ** -54
    rho = cp.full((16,) * 3, 1e3)
    gas = Fluid(simulation=sim, rho=rho, vx=cp.ones_like(rho), cs=10.0, rho_floor=1.0)
    gas.rho[1:3, 1:3, 1:3] = 1.0
    before = momentum(sink)
    density_before = gas.rho.copy()
    dm = sink.accrete_from_gas(gas, 1e-6, sound_speed=10.0)
    assert dm > 0.0 and float(sink.mass_res[1]) == 0.0
    assert float(sink.velocity_pending[1, 0]) == 2.0 ** -54, "inactive sink lost its pending velocity"
    lost = sum(Fraction(float(a)) - Fraction(float(b)) for a, b in zip(
        cp.asnumpy(density_before).flat, cp.asnumpy(gas.rho).flat)) * Fraction(float(sim.dV))
    assert abs(float(momentum(sink)[0] - before[0] - lost)) < 1e-12


def main():
    check_particles()
    check_gas()
    check_merge()
    check_small_pending()
    print("PASS: capture, gas accretion and merging keep the compensated mass and velocity pairs consistent")


if __name__ == "__main__":
    main()

"""Test: drain_reservoir moves the represented AND the pending (compensated) reservoir mass (SinkNBody.drain_reservoir).

The reservoir mass_res is a numerical buffer (not a physical disk). The ULDM absorption with uldm_to_reservoir=True credits it
through _credit, so the exact reservoir is the pair mass_res + mass_res_pending. The old drain moved only mass_res: with
reservoir_tau = 0 it left mass_res = 0 and a non-zero mass_res_pending behind (a negative or positive stray mass on a "empty"
reservoir) while mass_bh did not receive it; the total exact mass was changed by the pending part.

 1 absorption routed to the reservoir (mass_res = mass_bh = 1e9 Msun, increments of ~3.5e-7 are close to the ulp of 1.2e-7):
   the reservoir has a non-zero pending part
 2 tau = 0: ONE drain moves all represented and pending reservoir mass; reservoir pair exactly 0; the exact BH pair (rational
   arithmetic) gained exactly the exact reservoir pair; the exact total mass is unchanged; the velocity and the momentum are unchanged
 3 repeated drain calls: second call changes nothing; further absorption + drain moves the new mass; the exact total is the total
   absorbed (psi loss) at every point
 4 tau > 0: the fraction -expm1(-dt/tau) of both parts moves; the exact sums are conserved; two half steps = one step to 1e-15
 5 the plain old behaviour for contrast: draining only mass_res leaves the pending behind (shown with the same state)
 6 dt = 0 moves nothing, also for tau = 0; invalid dt raises and changes nothing"""

from fractions import Fraction
from pathlib import Path
import sys
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from test_sink_uldm_absorption_model import DT, M_BH, Field, make_sim, make_sink, plane_wave
from test_sink_uldm_transaction import exact_mass, quiet

SIGMA = 1.0


def exact(sink, name):
    return Fraction(float(getattr(sink, name)[0])) + Fraction(float(getattr(sink, name + "_pending")[0]))


def momentum(sink):
    return cp.asnumpy(cp.sum(sink.masses[:, None] * sink.velocities, axis=0))


def prepared(sim, tau, steps=30, velocity=(3.0, -1.0, 0.5)):
    sink = make_sink(sim, uldm_kernel_sigma=SIGMA, uldm_to_reservoir=True, reservoir_tau=tau, velocities=[list(velocity)])
    sink.mass_res = cp.asarray([M_BH])                                      # a large reservoir: increments are close to its ulp
    sink.masses = sink.mass_bh + sink.mass_res
    _, psi = plane_wave(sim)
    field = Field(psi.copy())
    for _ in range(steps):
        quiet(sink.accrete_from_uldm, [field], DT)
    return sink, field


def main():
    sim = make_sim()
    TOL = Fraction(1, 10 ** 22)            # rounding of pending + e: 1e-16 of the pending part, ~1e-31 of the mass

    # 1 + 2 tau = 0: everything moves at once
    sink, field = prepared(sim, tau=0.0)
    pending_res = float(sink.mass_res_pending[0])
    assert pending_res != 0.0 and float(sink.mass_res[0]) > M_BH, "the reservoir must hold a pending part for this test to prove anything"
    assert float(sink.mass_bh[0]) == M_BH and float(sink.mass_bh_pending[0]) == 0.0, "the absorption went to the reservoir only"
    res0, bh0, total0 = exact(sink, "mass_res"), exact(sink, "mass_bh"), exact(sink, "mass_res") + exact(sink, "mass_bh")
    p0, v0 = momentum(sink), cp.asnumpy(sink.velocities).copy()
    print(f"1 absorption to the reservoir: mass_res {float(sink.mass_res[0]):.9e}, pending {pending_res:.3e} "
          f"(ulp/2 = {0.5 * np.spacing(M_BH):.2e})")
    sink.drain_reservoir(DT)
    assert float(sink.mass_res[0]) == 0.0 and float(sink.mass_res_pending[0]) == 0.0, \
        f"the reservoir must be exactly empty, left {float(sink.mass_res[0])} + {float(sink.mass_res_pending[0])}"
    assert abs(exact(sink, "mass_bh") - bh0 - res0) <= TOL, "the BH pair must gain exactly the exact reservoir pair"
    assert abs(exact(sink, "mass_bh") + exact(sink, "mass_res") - total0) <= TOL, "the exact total mass changed"
    assert float(sink.masses[0]) == float(sink.mass_bh[0]) + float(sink.mass_res[0])
    assert np.array_equal(cp.asnumpy(sink.velocities), v0), "the velocity of a mass transfer inside one sink must not change"
    assert np.allclose(momentum(sink), p0, rtol=1.0e-15, atol=0.0), "momentum changed"
    print(f"2 tau = 0: one drain moved {float(res0):.9e} (represented + pending {pending_res:.3e}); reservoir exactly 0; "
          f"|exact BH gain - exact reservoir| = {float(abs(exact(sink, 'mass_bh') - bh0 - res0)):.1e}; momentum unchanged")

    # 3 repeated drain, then more absorption
    before = [cp.asnumpy(getattr(sink, n)).copy() for n in ("mass_bh", "mass_bh_pending", "mass_res", "mass_res_pending", "masses")]
    for _ in range(3):
        sink.drain_reservoir(DT)
    assert all(np.array_equal(b, cp.asnumpy(getattr(sink, n))) for b, n in
               zip(before, ("mass_bh", "mass_bh_pending", "mass_res", "mass_res_pending", "masses"))), "a repeated drain changed the state"
    absorbed = 0.0
    lost_before = exact_mass(field, sim)
    for _ in range(10):
        absorbed += quiet(sink.accrete_from_uldm, [field], DT)
        sink.drain_reservoir(DT)
        assert float(sink.mass_res[0]) == 0.0 and float(sink.mass_res_pending[0]) == 0.0
    psi_lost = float(lost_before - exact_mass(field, sim))
    gained = float(exact(sink, "mass_bh") - bh0 - res0)
    assert abs(gained - psi_lost) <= 1.0e-9 * psi_lost, f"BH gained {gained:.9e}, psi lost {psi_lost:.9e}"
    print(f"3 repeated drains are no-ops; 10 more absorb + drain cycles: BH gained {gained:.9e} = psi lost {psi_lost:.9e}")

    # 4 finite tau
    sink, _ = prepared(sim, tau=0.5)
    res0, bh0 = exact(sink, "mass_res"), exact(sink, "mass_bh")
    f = -np.expm1(-DT / 0.5)
    sink.drain_reservoir(DT)
    assert abs(exact(sink, "mass_res") + exact(sink, "mass_bh") - res0 - bh0) <= TOL
    assert abs(float(exact(sink, "mass_res") / res0) - (1.0 - f)) <= 1.0e-15, "the fraction -expm1(-dt/tau) of the exact reservoir moves"
    one, other = prepared(sim, tau=0.5)[0], prepared(sim, tau=0.5)[0]
    one.drain_reservoir(DT)
    other.drain_reservoir(DT / 2.0)
    other.drain_reservoir(DT / 2.0)
    assert abs(float(exact(one, "mass_res") - exact(other, "mass_res"))) <= 1.0e-6, "two half steps differ from one step"
    print(f"4 tau = 0.5: fraction {f:.3e} of the exact reservoir moved, exact total conserved to {float(TOL):.0e}; half steps agree")

    # 5 contrast: what the old drain (represented part only) does with the same state
    sink, _ = prepared(sim, tau=0.0)
    stray = float(sink.mass_res_pending[0])
    sink.mass_bh = sink.mass_bh + sink.mass_res                      # the old operations: mass_bh += mass_res; mass_res -= mass_res
    sink.mass_res = sink.mass_res - sink.mass_res
    assert float(sink.mass_res_pending[0]) == stray != 0.0 and float(sink.mass_res[0]) == 0.0
    print(f"5 contrast: draining only the represented part leaves a pending {stray:.3e} on an empty reservoir (the fixed drain leaves 0)")

    # 6 dt = 0 and invalid dt
    for tau in (0.0, 0.5):
        sink, _ = prepared(sim, tau=tau)
        before = [cp.asnumpy(getattr(sink, n)).copy() for n in ("mass_bh", "mass_bh_pending", "mass_res", "mass_res_pending")]
        sink.drain_reservoir(0.0)
        for bad in (-1.0, float("nan"), float("inf")):
            try:
                sink.drain_reservoir(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"dt = {bad} must raise")
        assert all(np.array_equal(b, cp.asnumpy(getattr(sink, n))) for b, n in
                   zip(before, ("mass_bh", "mass_bh_pending", "mass_res", "mass_res_pending")))
    print("6 dt = 0 moves nothing (also for tau = 0); invalid dt raises and changes nothing")
    print("PASS: the reservoir drain moves the represented and the pending mass exactly; nothing is lost or counted twice")


if __name__ == "__main__":
    main()

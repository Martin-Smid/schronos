"""Test: ULDM absorption is a transaction and its accounting is discrete (SinkNBody.accrete_from_uldm).

Regression tests for two review findings:
  (a) the old code changed psi inside the wave-function loop; an exception in a later field left earlier fields absorbed while the
      sink state was unchanged (a retry was then physically wrong);
  (b) the sink was credited with the theoretical exponential fraction, but the rounded psi lost a slightly different mass (the
      review measured 3.53e-7 lost vs 3.58e-7 credited, +1.2 %), and an increment far below the resolution of a 1e9 Msun BH was
      added with rounding (lost entirely).

 1 transaction: first field absorbing, second fails (Hui, zero effective speed): NOTHING changes; reverse order; invalid rates,
   non-finite coefficients / psi / sink state; a retry after the failure equals a fresh run
 2 credit = what psi actually lost: exact rational arithmetic on the stored psi (weak physical rate, where the theory is off by 1e-4)
 3 repeated weak absorption, increments below the resolution of the BH mass: mass_bh + mass_bh_pending equals the exact total
   field loss (rational arithmetic); the naive addition does not
 4 overlapping and coincident sinks: sum of the gains = psi loss, sink permutation invariance, equal gains for equal sinks
 5 momentum: the sinks gain what the spectral psi lost (independent spectral momentum), sinks at rest and moving
 6 zero optical depth (scale 0) and zero dt are exact no-ops
 7 warnings as errors (warnings.simplefilter("error", RuntimeWarning)): the "unresolved increment" warning used to be emitted AFTER
   psi, masses and velocities were committed but BEFORE the counters and the history, so a raised warning left a half-committed
   state; now it is emitted first and an exception leaves psi, masses, pending, velocities, counters, history and the report
   unchanged, and a following valid call works"""

from fractions import Fraction
from pathlib import Path
import math
import sys
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from test_sink_uldm_absorption_model import (BOX, DT, L, M_BH, RHO0, Field, expect_error, k0_of, make_sim, make_sink, plane_wave,
                                             scale_for)

SIGMA = 1.0
POSITION = (0.3, -0.2, 0.1)


def exact_mass(field, sim):
    """Exact (rational) sum of n^2 |psi|^2 dV over the stored psi values."""
    psi = cp.asnumpy(field.psi).astype(np.complex128).ravel()
    total = Fraction(0)
    for value in psi:
        total += Fraction(float(value.real)) ** 2 + Fraction(float(value.imag)) ** 2
    return total * Fraction(float(field.multiplicity)) ** 2 * Fraction(float(sim.dV))


def momentum(field, sim):
    """Independent spectral momentum of one field (not the code under test)."""
    psi = cp.asarray(field.psi)
    psi_k = np.fft.fftn(cp.asnumpy(psi))
    out = []
    for axis in range(3):
        k = 2.0 * np.pi * np.fft.fftfreq(psi.shape[axis], d=sim.dx[axis])
        shape = [1, 1, 1]
        shape[axis] = -1
        grad = np.fft.ifftn(1j * k.reshape(shape) * psi_k)
        out.append(field.multiplicity ** 2 * sim.h_bar_tilde * float(np.sum(np.imag(np.conj(cp.asnumpy(psi)) * grad))) * sim.dV)
    return np.array(out)


def state(sink, fields):
    return dict(psi=[cp.asnumpy(f.psi).copy() for f in fields],
                arrays={name: cp.asnumpy(getattr(sink, name)).copy()
                        for name in ("mass_bh", "mass_res", "masses", "velocities", "positions", "mass_bh_pending",
                                     "mass_res_pending", "velocity_pending")},
                scalars=(sink.total_accreted_mass, len(sink.accretion_history), sink.uldm_regularized_count,
                         sink.uldm_last_report, sink.E_diss_uldm_total))


def same(a, b):
    return (all(np.array_equal(x, y) for x, y in zip(a["psi"], b["psi"]))
            and all(np.array_equal(a["arrays"][n], b["arrays"][n]) for n in a["arrays"]) and a["scalars"] == b["scalars"])


def quiet(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args)


def check_transaction():
    sim = make_sim()
    k, moving = plane_wave(sim, mode=2)
    homogeneous = cp.full(moving.shape, np.sqrt(RHO0), dtype=cp.complex128)             # v_eff = 0 for a sink at rest
    scale = scale_for(sim, M_BH, 1.0e-3, SIGMA)

    for order in ("good first", "good second"):
        sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA, uldm_model="hui")
        good, bad = Field(moving.copy()), Field(homogeneous.copy())
        fields = [good, bad] if order == "good first" else [bad, good]
        before = state(sink, fields)
        expect_error(lambda: sink.accrete_from_uldm(fields, DT))
        assert same(before, state(sink, fields)), f"{order}: a failed absorption changed the state"
        # a retry is valid: the failing field is removed, the result equals a fresh sink acting on the good field alone
        result = sink.accrete_from_uldm([good], DT)
        fresh_sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA, uldm_model="hui")
        fresh_field = Field(moving.copy())
        expected = fresh_sink.accrete_from_uldm([fresh_field], DT)
        assert result == expected and bool((good.psi == fresh_field.psi).all()), f"{order}: the retry differs from a fresh run"
        assert float(sink.mass_bh[0]) == float(fresh_sink.mass_bh[0])
    print("1 failing second / first field (Hui, zero effective speed): psi, masses, pending, velocities, counters, report unchanged; "
          "the retry equals a fresh run")

    # the old behaviour for contrast: restoring psi alone is not enough, so check every kind of failure
    nan_psi = moving.copy()
    nan_psi[3, 3, 3] = complex(float("nan"), 0.0)
    cases = {
        "non-finite psi in the second field": lambda s, f: (f.append(Field(nan_psi.copy())), None)[1],
        "non-finite multiplicity": lambda s, f: setattr(f[0], "multiplicity", float("nan")),
        "wrong psi shape": lambda s, f: setattr(f[0], "psi", f[0].psi[:-1]),
        "NaN scale": lambda s, f: setattr(s, "uldm_cross_section_scale", float("nan")),
        "inf scale": lambda s, f: setattr(s, "uldm_cross_section_scale", float("inf")),
        "negative scale": lambda s, f: setattr(s, "uldm_cross_section_scale", -1.0),
        "NaN kernel width": lambda s, f: setattr(s, "uldm_kernel_sigma", float("nan")),
        "non-finite BH mass": lambda s, f: setattr(s, "mass_bh", cp.asarray([float("nan")])),
        "zero BH mass": lambda s, f: setattr(s, "mass_bh", cp.asarray([0.0])),
        "non-finite velocity": lambda s, f: setattr(s, "velocities", cp.asarray([[float("inf"), 0.0, 0.0]])),
        "overflowing coefficient": lambda s, f: setattr(s, "uldm_cross_section_scale", 1.0e300),
    }
    for label, break_it in cases.items():
        sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA)
        fields = [Field(moving.copy()), Field(moving.copy())]
        break_it(sink, fields)
        if label == "overflowing coefficient":                      # a finite scale whose coefficient overflows: k0 * scale = inf
            sink.mass_bh = cp.asarray([1.0e160])
            sink.masses = sink.mass_bh + sink.mass_res
        snapshot = {"psi": [cp.asnumpy(f.psi).copy() for f in fields], "mass": cp.asnumpy(sink.mass_bh).copy(),
                    "v": cp.asnumpy(sink.velocities).copy(), "n": len(sink.accretion_history), "report": sink.uldm_last_report}
        try:
            sink.accrete_from_uldm(fields, DT)
        except (ValueError, FloatingPointError):
            pass
        else:
            raise AssertionError(f"{label}: no exception")
        assert all(np.array_equal(cp.asnumpy(f.psi), p, equal_nan=True) for f, p in zip(fields, snapshot["psi"])), label
        assert np.array_equal(cp.asnumpy(sink.mass_bh), snapshot["mass"], equal_nan=True) and sink.uldm_last_report is snapshot["report"]
        assert np.array_equal(cp.asnumpy(sink.velocities), snapshot["v"], equal_nan=True) and len(sink.accretion_history) == snapshot["n"]
    print(f"1 {len(cases)} invalid inputs (psi, multiplicity, shapes, rates, scale, width, BH mass, velocity, overflow): ValueError, "
          f"nothing changed")


def check_actual_loss():
    sim = make_sim()
    _, psi = plane_wave(sim)
    for multiplicity in (1, 2):
        sink = make_sink(sim, uldm_kernel_sigma=SIGMA)                     # physical rate (scale 1): optical depth ~1e-12
        field = Field(psi.copy(), multiplicity)
        before = exact_mass(field, sim)
        dM = quiet(sink.accrete_from_uldm, [field], DT)
        lost = float(before - exact_mass(field, sim))
        report = sink.uldm_last_report
        theory = report["dM_expected"]
        print(f"2 physical rate, multiplicity {multiplicity}: credited {dM:.8e}, psi lost (exact rational) {lost:.8e}, "
              f"theory {theory:.8e} (theory - lost = {theory - lost:.1e})")
        assert abs(dM - lost) <= 1.0e-10 * lost, "the sinks must be credited with what psi lost"
        assert abs(report["dM_field"] - lost) <= 1.0e-10 * lost
        assert abs(sink.pending_mass_total()) <= 1.0e-7           # at most ulp / 2 of 1e9


def check_repeated_weak():
    sim = make_sim()
    _, psi = plane_wave(sim)
    # increments 20-100 times below half an ulp of M_bh = 1e9 (ulp = 1.2e-7)
    for scale, label in ((1.0, "physical rate"), (0.01, "1 % of the physical rate")):
        sink = make_sink(sim, uldm_kernel_sigma=SIGMA, uldm_cross_section_scale=scale)
        field = Field(psi.copy())
        before = exact_mass(field, sim)
        naive = M_BH
        credited = []
        for _ in range(200):
            dM = quiet(sink.accrete_from_uldm, [field], DT)
            credited.append(dM)
            naive = naive + dM                                         # what a plain `mass += dM` does
        lost = before - exact_mass(field, sim)
        exact_gain = Fraction(float(sink.mass_bh[0])) + Fraction(float(sink.mass_bh_pending[0])) - Fraction(M_BH)
        naive_error = abs(Fraction(naive) - Fraction(M_BH) - lost) / lost
        error = abs(exact_gain - lost) / lost
        print(f"3 {label}, 200 steps, dM per step {credited[0]:.2e} (ulp/2 of M_bh = 6e-8): total lost {float(lost):.6e}; compensated mass_bh + pending "
              f"error {float(error):.1e}, plain addition error {float(naive_error):.1e}")
        assert abs(sum(credited) - float(lost)) <= 1.0e-9 * float(lost)
        assert error < Fraction(1, 10 ** 9), "mass_bh + pending must equal the mass psi lost"
        assert error < naive_error / 100 or naive_error == 0 or error < Fraction(1, 10 ** 12)
        assert abs(float(sink.mass_bh_pending[0])) <= 0.5 * np.spacing(M_BH) * (1 + 1e-12), "pending is below half an ulp"
        # the sum seen by gravity is the correctly rounded exact total
        assert float(sink.mass_bh[0]) == float(Fraction(M_BH) + exact_gain)


def check_overlapping_and_permutation():
    sim = make_sim()
    _, psi = plane_wave(sim, mode=2)
    positions = [POSITION, (0.9, 0.1, -0.2), (0.9, 0.1, -0.2), (-2.0, 1.0, 0.5)]            # sinks 1 and 2 coincide
    masses = [M_BH, 2.0 * M_BH, 2.0 * M_BH, 0.5 * M_BH]
    velocities = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, -2.0, 1.0]]
    scale = scale_for(sim, M_BH, 1.0e-3, SIGMA)

    def run(order):
        sink = make_sink(sim, masses=[masses[i] for i in order], positions=[positions[i] for i in order],
                         velocities=[velocities[i] for i in order], uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA)
        field = Field(psi.copy())
        before = exact_mass(field, sim)
        p_before = momentum(field, sim)
        dM = sink.accrete_from_uldm([field], DT)
        lost = float(before - exact_mass(field, sim))
        gains = np.empty(4)
        velocity = np.empty((4, 3))
        for slot, original in enumerate(order):
            gains[original] = float(sink.mass_bh[slot]) + float(sink.mass_bh_pending[slot]) - masses[original]
            velocity[original] = cp.asnumpy(sink.velocities[slot])
        return dM, lost, gains, velocity, field, p_before, sink

    dM, lost, gains, velocity, field, p_before, sink = run([0, 1, 2, 3])
    print(f"4 four sinks (two coincide): sum of the gains {gains.sum():.8e}, psi lost {lost:.8e}, gains {gains}")
    assert abs(gains.sum() - lost) <= 1.0e-10 * lost and abs(dM - lost) <= 1.0e-10 * lost
    assert abs(gains[1] / gains[2] - 1.0) < 1.0e-12 and np.allclose(velocity[1], velocity[2], rtol=1.0e-12, atol=0.0), \
        "coincident sinks of equal mass must get equal mass and momentum"
    for order in ([3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]):
        dM_o, lost_o, gains_o, velocity_o, field_o, _, _ = run(order)
        assert np.allclose(gains_o, gains, rtol=1.0e-10, atol=0.0), f"permutation {order}: gains differ"
        assert np.allclose(velocity_o, velocity, rtol=1.0e-9, atol=1.0e-9 * np.abs(velocity).max()), f"permutation {order}: velocities differ"
        assert float(cp.abs(field_o.psi - field.psi).max()) <= 1.0e-12 * float(cp.abs(field.psi).max())
    print("4 sink permutations (3 orders): gains, velocities and psi agree to 1e-10 (floating-point summation order only)")


def check_momentum():
    sim = make_sim()
    _, psi = plane_wave(sim, mode=2)
    scale = scale_for(sim, M_BH, 1.0e-3, SIGMA)
    for label, velocities in (("at rest", [[0.0] * 3, [0.0] * 3]), ("moving", [[2.0, 1.0, 0.0], [-1.0, 0.5, 3.0]])):
        sink = make_sink(sim, masses=[M_BH, 3.0 * M_BH], positions=[POSITION, (0.9, 0.1, -0.2)], velocities=velocities,
                         uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA)
        fields = [Field(psi.copy(), 2), Field(cp.roll(psi, 3, axis=1) * 0.5, 1)]
        p_psi_before = sum(momentum(f, sim) for f in fields)
        p_sink_before = cp.asnumpy(cp.sum((sink.masses)[:, None] * sink.velocities, axis=0))
        quiet(sink.accrete_from_uldm, fields, DT)
        p_psi_after = sum(momentum(f, sim) for f in fields)
        p_sink_after = cp.asnumpy(cp.sum((sink.masses)[:, None] * sink.velocities, axis=0))
        lost, gained = p_psi_before - p_psi_after, p_sink_after - p_sink_before
        scale_p = np.abs(lost).max()
        print(f"5 momentum, sinks {label}: psi lost {lost}, sinks gained {gained}, |diff| / transferred = "
              f"{np.abs(lost - gained).max() / scale_p:.1e}")
        assert np.abs(lost - gained).max() <= 1.0e-9 * scale_p
        report = sink.uldm_last_report
        # the continuum allocation alone is off by the discrete correction; the final state is not
        cont = np.array(report["dP_continuum"])
        print(f"   continuum total {cont}, discrete total {np.array(report['dP_psi'])}")
        assert np.allclose(report["dP_psi"], lost, rtol=1.0e-9, atol=1.0e-9 * scale_p)


def check_zero():
    sim = make_sim()
    _, psi = plane_wave(sim)
    for label, scale, dt in (("scale 0 (zero optical depth)", 0.0, DT), ("dt = 0", 1.0, 0.0)):
        sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA)
        field = Field(psi.copy())
        before = state(sink, [field])
        assert sink.accrete_from_uldm([field], dt) == 0.0
        after = state(sink, [field])
        assert all(np.array_equal(x, y) for x, y in zip(before["psi"], after["psi"]))
        assert all(np.array_equal(before["arrays"][n], after["arrays"][n]) for n in before["arrays"])
        assert sink.total_accreted_mass == 0.0 and not sink.accretion_history
    print("6 zero optical depth and zero dt: exact no-ops")


def check_warning_safe():
    sim = make_sim()
    _, psi = plane_wave(sim)
    cases = (("increment below the resolution of psi (physical rate)", dict(uldm_kernel_sigma=SIGMA)),
             ("unresolved kernel (sigma < dx / 2)", dict(uldm_kernel_sigma=0.1)))
    for label, attrs in cases:
        sink = make_sink(sim, **attrs)
        fields = [Field(psi.copy()), Field(psi.copy(), 2)]
        before = state(sink, fields)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                sink.accrete_from_uldm(fields, DT)
            except RuntimeWarning:
                pass
            else:
                raise AssertionError(f"{label}: the warning did not occur, the test proves nothing")
        assert same(before, state(sink, fields)), f"{label}: a raised warning left a partly committed state"
        assert sink.total_accreted_mass == 0.0 and not sink.accretion_history and sink.uldm_last_report is None
        # the same call with the warning allowed works normally and equals a fresh run
        fresh, fresh_fields = make_sink(sim, **attrs), [Field(psi.copy()), Field(psi.copy(), 2)]
        quiet(fresh.accrete_from_uldm, fresh_fields, DT)
        result = quiet(sink.accrete_from_uldm, fields, DT)
        assert result > 0.0 and result == fresh.total_accreted_mass == sink.total_accreted_mass
        assert len(sink.accretion_history) == 1 and sink.uldm_last_report is not None
        assert all(bool((a.psi == b.psi).all()) for a, b in zip(fields, fresh_fields))
        assert float(sink.mass_bh[0]) == float(fresh.mass_bh[0]) and float(sink.mass_bh_pending[0]) == float(fresh.mass_bh_pending[0])
        print(f"7 {label}: RuntimeWarning as error -> nothing changed (psi of both fields, masses, pending, velocities, counters, "
              f"history, report); the retry equals a fresh run")


def main():
    check_transaction()
    check_warning_safe()
    check_actual_loss()
    check_repeated_weak()
    check_overlapping_and_permutation()
    check_momentum()
    check_zero()
    print("PASS: ULDM absorption is transactional; the sinks gain exactly what psi lost (mass: exact rational check, momentum: "
          "independent spectral momentum); sub-resolution increments are kept in the compensated pending mass")


if __name__ == "__main__":
    main()

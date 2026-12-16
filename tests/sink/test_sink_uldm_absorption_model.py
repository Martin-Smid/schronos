"""Test: numerical model of the ULDM absorption by sinks (SinkNBody.accrete_from_uldm).

Physical-rate tests use uldm_cross_section_scale = 1; the tests with an enlarged scale (artificial acceleration, marked
"scaled") only check the numerics. Nothing here validates the astrophysical accuracy of the closure.

 1 normalisation and periodicity of the kernel                 2 one sink: exponential damping exp(-Gamma dt), analytic
 3 several sinks: rates add before exponentiation              4 mass allocation between overlapping sinks
 5 weak absorption (expm1) and the floating-point limit        6 mass and momentum of a plane wave (+ discrete residual)
 7 effective velocity: plane wave, amplitude gradient, Galilean boost
 8 zero velocity / density / dt                                9 invalid dt, scale, model, kernel width
10 Hui enhancement: weak and strong limits (formula and end to end)
11 BH mass, not BH + reservoir mass, sets the rate             12 several wave functions with multiplicity
13 resolution with a fixed physical kernel width               14 (checkpoint) see tests/other/test_checkpoint_switches.py"""

from pathlib import Path
import sys
import io
import contextlib
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, _periodic_kernel, effective_speed, hui_enhancement
from schronos.Classes.Simulation_Class import Simulation_Class

BOX, RHO0, M_BH, DT = 8.0, 1.0e4, 1.0e9, 1.0e-3
L = 2.0 * BOX


class Field:
    """Minimal wave function: psi, multiplicity and its density |multiplicity psi|^2."""

    def __init__(self, psi, multiplicity=1):
        self.psi = psi
        self.multiplicity = multiplicity

    def calculate_density(self):
        return cp.abs(self.multiplicity * self.psi).astype(cp.float64) ** 2


def make_sim(N=16):
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=DT, h=DT, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def make_sink(sim, masses=(M_BH,), positions=((0.3, -0.2, 0.1),), velocities=None, **attrs):
    velocities = [[0.0, 0.0, 0.0]] * len(masses) if velocities is None else velocities
    sink = SinkNBody(simulation=sim, N_sinks=len(masses), initial_masses=list(masses), initial_positions=[list(p) for p in positions],
                     initial_velocities=velocities)
    for name, value in attrs.items():
        setattr(sink, name, value)          # instance attributes: the class defaults stay untouched
    return sink


def plane_wave(sim, mode=1, amplitude=np.sqrt(RHO0)):
    k = 2.0 * np.pi * mode / L
    return k, (amplitude * cp.exp(1j * k * cp.asarray(sim.grids[0]))).astype(cp.complex128)


def k0_of(sim, mass):
    return 16.0 * np.pi * sim.G ** 2 * mass ** 2 / sim.c ** 3


def scale_for(sim, mass, target, sigma):
    """cross-section scale giving K W_max dt = target for the kernel of width sigma"""
    return target / (k0_of(sim, mass) * (2.0 * np.pi * sigma ** 2) ** -1.5 * DT)


def kernel(sim, position, sigma):
    return _periodic_kernel(sim, np.asarray(position, dtype=float), sigma)


def expect_error(function, exc=ValueError):
    try:
        function()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} expected")


# ------------------------------------------------------------------------------------------------------------------
def check_kernel():
    sim = make_sim()
    for position in ((0.3, -0.2, 0.1), (7.9, -7.9, 0.0), (-8.0, 8.0, 8.0)):
        for sigma in (0.6, 1.0, 2.5):
            W = kernel(sim, position, sigma)
            norm = float(cp.sum(W)) * sim.dV
            assert abs(norm - 1.0) < 1.0e-14 and float(W.min()) >= 0.0, f"kernel norm {norm}"
    # periodic: a sink on the lower edge and one shifted by a box length give the same kernel
    assert float(cp.abs(kernel(sim, (-8.0, 0.1, 0.2), 1.0) - kernel(sim, (8.0, 0.1, 0.2), 1.0)).max()) < 1.0e-15
    expect_error(lambda: kernel(sim, (0.5, 0.5, 0.5), 1.0e-3))            # underflows on every cell: not resolved
    print("1 kernel: sum(W) dV = 1 to 1e-14, periodic, unresolved width rejected")


def check_damping_and_sum():
    sim = make_sim()
    sigma = 1.0
    scale = scale_for(sim, M_BH, 0.8, sigma)
    _, psi = plane_wave(sim)
    rho0 = RHO0

    # 2 one sink: rho_new = rho0 exp(-Gamma dt)
    pos = (0.3, -0.2, 0.1)
    sink = make_sink(sim, positions=[pos], uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma)
    field = Field(psi.copy())
    gamma = scale * k0_of(sim, M_BH) * kernel(sim, pos, sigma)
    sink.accrete_from_uldm([field], DT)
    err = float(cp.abs(field.calculate_density() / (rho0 * cp.exp(-gamma * DT)) - 1.0).max())
    print(f"2 scaled: max |rho / (rho0 exp(-Gamma dt)) - 1| = {err:.1e} (optical depth up to {float(gamma.max()) * DT:.2f})")
    assert err < 1.0e-13

    # 3 two overlapping sinks: the rates add before exponentiation (the sum of two clipped fractions would differ)
    pos2 = (0.9, 0.1, -0.2)
    masses = (M_BH, 2.0 * M_BH)
    sink2 = make_sink(sim, masses=masses, positions=[pos, pos2], uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma)
    field2 = Field(psi.copy())
    g1 = scale * k0_of(sim, masses[0]) * kernel(sim, pos, sigma)
    g2 = scale * k0_of(sim, masses[1]) * kernel(sim, pos2, sigma)
    dM = sink2.accrete_from_uldm([field2], DT)
    err = float(cp.abs(field2.calculate_density() / (rho0 * cp.exp(-(g1 + g2) * DT)) - 1.0).max())
    wrong = float(cp.abs((1 - (1 - cp.exp(-g1 * DT)) - (1 - cp.exp(-g2 * DT))) - cp.exp(-(g1 + g2) * DT)).max())
    print(f"3 scaled, two sinks: max error against exp(-(G1+G2) dt) = {err:.1e}; the summed-fraction formula would be off by {wrong:.1e}")
    assert err < 1.0e-13 and wrong > 1.0e-3

    # 4 allocation: dM_s = int rho0 (1 - exp(-G dt)) G_s / G dV
    G = g1 + g2
    expected = [float(cp.sum(rho0 * (-cp.expm1(-G * DT)) * g / G)) * sim.dV for g in (g1, g2)]
    gains = cp.asnumpy(sink2.mass_bh) - np.array(masses)
    print(f"4 scaled allocation: sink gains {gains}, expected {expected}")
    assert np.allclose(gains, expected, rtol=1.0e-9) and abs(dM - sum(expected)) <= 1.0e-9 * dM
    lost = RHO0 * sim.dV * N_CELLS(sim) - float(cp.sum(field2.calculate_density())) * sim.dV
    assert abs(lost - dM) <= 1.0e-12 * RHO0 * sim.dV * N_CELLS(sim)


def N_CELLS(sim):
    return sim.N ** 3


def check_weak_and_physical():
    sim = make_sim()
    sigma = 1.0
    _, psi = plane_wave(sim)
    # physical rate (scale = 1): dM = K0 rho0 dt, K0 = 16 pi G^2 M_bh^2 / c^3, from the BH mass
    sink = make_sink(sim, uldm_kernel_sigma=sigma)
    dM = sink.accrete_from_uldm([Field(psi.copy())], DT)
    expected = k0_of(sim, M_BH) * RHO0 * DT
    print(f"5 physical rate: dM = {dM:.6e}, K0 rho0 dt = {expected:.6e}, ratio - 1 = {dM / expected - 1:.1e} "
          f"(K0 W dt = {k0_of(sim, M_BH) * float(kernel(sim, (0.3, -0.2, 0.1), sigma).max()) * DT:.1e})")
    # the tails of the kernel with K W dt / 2 below 1e-16 cannot change psi: that part is not removed and not credited (reported)
    missing = sink.uldm_last_report["unresolved_mass_fraction"]
    print(f"   missing fraction from the unresolved tails: {missing:.2e}")
    # the sink gets what psi actually lost (rounded psi), which differs from the theoretical rate by the quantisation of psi:
    # relative ~1e-16 / (K W dt) per cell, i.e. 1e-4 here. Crediting the theory instead created mass (1.2 % in the review).
    report = sink.uldm_last_report
    print(f"   dM_field (psi lost) {report['dM_field']:.6e}, quantisation error {report['quantization_error']:.2e}")
    assert abs(dM - report['dM_field']) <= 1.0e-12 * dM
    assert abs(dM / expected - 1.0 + missing) < 1.0e-3 and missing < 1.0e-3

    # weak (scaled, optical depth ~1e-12): the removed mass follows K rho dt through expm1, exp(-x) - 1 would lose digits
    for target in (1.0e-9, 1.0e-12):
        sink = make_sink(sim, uldm_cross_section_scale=scale_for(sim, M_BH, target, sigma), uldm_kernel_sigma=sigma)
        scale = sink.uldm_cross_section_scale
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dM = sink.accrete_from_uldm([Field(psi.copy())], DT)
        expected = scale * k0_of(sim, M_BH) * RHO0 * DT
        missing = sink.uldm_last_report["unresolved_mass_fraction"]
        print(f"5 scaled weak absorption (K W dt <= {target:.0e}): dM / (K rho0 dt) - 1 = {dM / expected - 1:.1e}, "
              f"unresolved tails {missing:.1e}")
        assert abs(dM - sink.uldm_last_report['dM_field']) <= 1.0e-12 * dM          # credit = what psi lost
        assert abs(dM / expected - 1.0 + missing) < max(1.0e-6, 2.0e-15 / target)   # quantisation of psi: ~eps / optical depth

    # below the floating-point resolution of psi: nothing is removed, nothing credited, and it is reported
    sink = make_sink(sim, uldm_cross_section_scale=scale_for(sim, M_BH, 1.0e-20, sigma), uldm_kernel_sigma=sigma)
    field = Field(psi.copy())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dM = sink.accrete_from_uldm([field], DT)
    report = sink.uldm_last_report
    print(f"5 below resolution: dM {dM}, unresolved fraction {report['unresolved_mass_fraction']:.2f}, warnings {len(caught)}")
    assert dM == 0.0 and report["unresolved_mass_fraction"] > 0.99 and bool((field.psi == psi).all())
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert float(sink.mass_bh[0]) == M_BH


def check_plane_wave_momentum():
    sim = make_sim()
    sigma = 1.0
    k, psi = plane_wave(sim, mode=2)
    sink = make_sink(sim, uldm_cross_section_scale=scale_for(sim, M_BH, 0.5, sigma), uldm_kernel_sigma=sigma)
    field = Field(psi.copy())

    def momentum(f):
        grad = cp.fft.ifftn(1j * sim.k_space[0] * cp.fft.fftn(f.psi))
        return float(cp.sum(sim.h_bar_tilde * cp.imag(cp.conj(f.psi) * grad))) * sim.dV

    p0, m0 = momentum(field), float(cp.sum(field.calculate_density())) * sim.dV
    dM = sink.accrete_from_uldm([field], DT)
    p1, m1 = momentum(field), float(cp.sum(field.calculate_density())) * sim.dV
    credited = float(sink.masses[0] * sink.velocities[0, 0])
    print(f"6 scaled plane wave: dM {dM:.6e}, psi lost {m0 - m1:.6e}; momentum credited {credited:.6e}, psi lost "
          f"{p0 - p1:.6e}, residual {abs((p0 - p1) - credited) / abs(credited):.1e}; dM hbar k = {dM * sim.h_bar_tilde * k:.6e}")
    assert abs(dM - (m0 - m1)) <= 1.0e-12 * m0
    # the sink gets the momentum that the spectral psi actually lost (discrete accounting: the remainder of the continuum
    # allocation is distributed in proportion to dM_s); the continuum value hbar_tilde k dM differs by the missing product
    # rule of the spectral derivative after the damping (2e-4 here)
    assert abs((p0 - p1) - credited) <= 1.0e-9 * abs(credited), "momentum of psi and credited momentum differ"
    assert abs(credited / (dM * sim.h_bar_tilde * k) - 1.0) < 1.0e-3


def check_effective_speed():
    sim = make_sim(32)                                       # fine grid: the boosted blob must not alias
    sigma = 1.2
    hbar = sim.h_bar_tilde
    pos = (0.3, -0.2, 0.1)
    W = kernel(sim, pos, sigma)

    def grad_of(psi):
        psi_k = cp.fft.fftn(psi)
        return [cp.fft.ifftn(1j * sim.k_space[d] * psi_k) for d in range(3)]

    k, psi = plane_wave(sim, mode=3)
    v_wave = hbar * k
    # plane wave: the relative speed, for a sink at rest and for moving sinks (vector difference)
    for velocity in ((0.0, 0.0, 0.0), (0.4 * v_wave, 0.0, 0.0), (2.0 * v_wave, 0.0, 0.0), (0.0, 0.7, -0.3)):
        v_eff, rho_w = effective_speed(W, psi, grad_of(psi), hbar, velocity, sim.dV)
        expected = np.sqrt((v_wave - velocity[0]) ** 2 + velocity[1] ** 2 + velocity[2] ** 2)
        assert abs(v_eff - expected) <= 1.0e-12 * max(v_wave, 1.0), f"plane wave: {v_eff} vs {expected}"
        assert abs(rho_w - RHO0) <= 1.0e-12 * RHO0
    # comoving sink: exactly zero (no cancellation of an expanded form)
    v_eff, _ = effective_speed(W, psi, grad_of(psi), hbar, (v_wave, 0.0, 0.0), sim.dV)
    assert v_eff < 1.0e-12 * v_wave, f"comoving plane wave: v_eff = {v_eff}"
    # amplitude gradient: a standing real Gaussian at rest has no bulk velocity but v_eff > 0 (kinetic gradient energy)
    x, y, z = [cp.asarray(g) for g in sim.grids]
    w = 1.5
    blob = (cp.exp(-((x - 0.3) ** 2 + (y + 0.2) ** 2 + (z - 0.1) ** 2) / (2 * w ** 2))).astype(cp.complex128)
    v_blob, _ = effective_speed(W, blob, grad_of(blob), hbar, (0.0, 0.0, 0.0), sim.dV)
    assert v_blob > 0.0
    # Galilean boost: psi -> psi exp(i v.x / hbar_tilde) and V -> V + v leave v_eff unchanged
    boost = 2.0 * np.pi * 2 / L * hbar                        # commensurate with the periodic box
    boosted = blob * cp.exp(1j * boost * x / hbar)
    v_boosted, _ = effective_speed(W, boosted, grad_of(boosted), hbar, (boost, 0.0, 0.0), sim.dV)
    print(f"7 v_eff: plane wave = relative speed (1e-12), blob at rest {v_blob:.4f}, boosted blob + sink {v_boosted:.4f} "
          f"(difference {abs(v_boosted - v_blob):.1e})")
    assert abs(v_boosted - v_blob) <= 1.0e-6 * v_blob                          # exact in the continuum; aliasing of the blob only
    # the Madelung bulk velocity alone would give 0 for the blob
    v_eff_zero_density, rho_w = effective_speed(W, 0.0 * blob, grad_of(0.0 * blob), hbar, (1.0, 0.0, 0.0), sim.dV)
    assert v_eff_zero_density == 0.0 and rho_w == 0.0


def check_zero_and_invalid():
    sim = make_sim()
    sigma = 1.0
    _, psi = plane_wave(sim)
    scale = scale_for(sim, M_BH, 0.1, sigma)
    # zero density, zero dt
    for model in ("area", "hui"):
        sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma, uldm_model=model)
        empty = Field(0.0 * psi)
        assert sink.accrete_from_uldm([empty], DT) == 0.0 and bool(cp.isfinite(empty.psi).all())
        field = Field(psi.copy())
        assert sink.accrete_from_uldm([field], 0.0) == 0.0 and bool((field.psi == psi).all()), "dt = 0 must be a no-op"
        assert float(sink.mass_bh[0]) == M_BH
    # negative / non-finite dt, scale, width, model, min speed: ValueError and no change of the state
    sink = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma)
    field = Field(psi.copy())
    for bad in (-DT, float("nan"), float("inf")):
        expect_error(lambda: sink.accrete_from_uldm([field], bad))
    for name, value in (("uldm_cross_section_scale", -1.0), ("uldm_cross_section_scale", float("nan")),
                        ("uldm_cross_section_scale", float("inf")), ("uldm_kernel_sigma", 0.0), ("uldm_kernel_sigma", -1.0),
                        ("uldm_model", "bucciotti"), ("uldm_min_speed", -1.0)):
        broken = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma)
        setattr(broken, name, value)
        expect_error(lambda: broken.accrete_from_uldm([field], DT))
    assert bool((field.psi == psi).all()) and float(sink.mass_bh[0]) == M_BH, "invalid input changed the state"
    # scale 0 absorbs nothing
    sink0 = make_sink(sim, uldm_cross_section_scale=0.0, uldm_kernel_sigma=sigma)
    assert sink0.accrete_from_uldm([field], DT) == 0.0
    print("8-9 zero density / zero dt / zero scale are no-ops; invalid dt, scale, width, model and min speed raise")


def check_hui():
    # the formula: S(0) = 1, S = 1 + xi/2 + ... for small xi, S -> xi for large xi, stable at tiny xi
    assert hui_enhancement(0.0) == 1.0
    for xi in (1.0e-12, 1.0e-6, 1.0e-3):
        assert abs(hui_enhancement(xi) / (1.0 + xi / 2.0 + xi ** 2 / 12.0) - 1.0) < 1.0e-12
    for xi in (50.0, 1.0e3, 1.0e8):
        assert abs(hui_enhancement(xi) / xi - 1.0) < 1.0e-12
    assert abs(hui_enhancement(1.0) - 1.0 / (1.0 - np.exp(-1.0))) < 1.0e-14
    expect_error(lambda: hui_enhancement(-1.0))

    # end to end on a plane wave, the sink at rest: dM_hui / dM_area = S(xi), xi = 2 pi G M_bh / (hbar_tilde v)
    sim = make_sim()
    sigma = 1.0
    k, psi = plane_wave(sim, mode=1)
    v = sim.h_bar_tilde * k
    for mass in (1.0e3, 1.0e5, 1.0e7, 1.0e9, 1.0e11):
        scale = scale_for(sim, mass, 1.0e-3, sigma)
        results = {}
        for model in ("area", "hui"):
            sink = make_sink(sim, masses=(mass,), uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma, uldm_model=model)
            results[model] = sink.accrete_from_uldm([Field(psi.copy())], DT)
        xi = 2.0 * np.pi * sim.G * mass / (sim.h_bar_tilde * v)
        ratio = results["hui"] / results["area"]
        print(f"10 hui (scaled): M_bh {mass:.0e}, xi = {xi:.3e}, dM_hui / dM_area = {ratio:.6f}, S(xi) = {hui_enhancement(xi):.6f}")
        # the optical depth is 1e-3 only for the area model: with S(xi) up to 1e5 the hui one saturates, so compare the rate
        # (small optical depth) only where S stays moderate
        if hui_enhancement(xi) < 20.0:
            assert abs(ratio / hui_enhancement(xi) - 1.0) < 5.0e-3
    # the weak and the strong limit with the optical depth kept small by rescaling the cross-section
    for mass, label in ((1.0e3, "weak"), (1.0e11, "strong")):
        xi = 2.0 * np.pi * sim.G * mass / (sim.h_bar_tilde * v)
        S = hui_enhancement(xi)
        scale = scale_for(sim, mass, 1.0e-4 / S, sigma)
        out = {}
        for model in ("area", "hui"):
            sink = make_sink(sim, masses=(mass,), uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma, uldm_model=model)
            out[model] = sink.accrete_from_uldm([Field(psi.copy())], DT)
        print(f"10 hui {label} limit: xi = {xi:.3e}, ratio {out['hui'] / out['area']:.8f}, S = {S:.8f}")
        assert abs(out["hui"] / out["area"] / S - 1.0) < 1.0e-3
        assert (label == "weak" and abs(S - 1.0) < 1.0e-2) or (label == "strong" and abs(S / xi - 1.0) < 1.0e-6)

    # singular limit: a sink comoving with the plane wave has v_eff = 0
    comoving = make_sink(sim, velocities=[[v, 0.0, 0.0]], uldm_cross_section_scale=scale_for(sim, M_BH, 1.0e-3, sigma),
                         uldm_kernel_sigma=sigma, uldm_model="hui")
    expect_error(lambda: comoving.accrete_from_uldm([Field(psi.copy())], DT))
    comoving.uldm_min_speed = 0.5 * v                                          # explicit, reported regularisation
    xi = 2.0 * np.pi * sim.G * M_BH / (sim.h_bar_tilde * 0.5 * v)
    comoving.uldm_cross_section_scale = scale_for(sim, M_BH, 1.0e-4, sigma) / hui_enhancement(xi)      # keep it linear
    dM = comoving.accrete_from_uldm([Field(psi.copy())], DT)
    expected = comoving.uldm_cross_section_scale * k0_of(sim, M_BH) * RHO0 * DT * hui_enhancement(xi)
    print(f"10 hui at v_eff = 0: raises; with uldm_min_speed it uses it (dM / expected - 1 = {dM / expected - 1:.1e}), "
          f"count {comoving.uldm_regularized_count}, report {comoving.uldm_last_report['regularized_evaluations']}")
    assert comoving.uldm_regularized_count == 1 and abs(dM / expected - 1.0) < 1.0e-3 * 10


def check_bh_mass_sets_rate():
    sim = make_sim()
    sigma = 1.0
    _, psi = plane_wave(sim)
    a = make_sink(sim, uldm_cross_section_scale=scale_for(sim, M_BH, 1.0e-3, sigma), uldm_kernel_sigma=sigma)
    b = make_sink(sim, uldm_cross_section_scale=a.uldm_cross_section_scale, uldm_kernel_sigma=sigma)
    b.mass_res = cp.asarray([5.0 * M_BH])
    b.masses = b.mass_bh + b.mass_res
    dM_a, dM_b = a.accrete_from_uldm([Field(psi.copy())], DT), b.accrete_from_uldm([Field(psi.copy())], DT)
    print(f"11 reservoir 5 M_bh: dM {dM_b:.6e} vs no reservoir {dM_a:.6e}")
    assert abs(dM_b / dM_a - 1.0) < 1.0e-12, "the rate must depend on M_bh, not on M_bh + M_res"
    assert float(b.mass_res[0]) == 5.0 * M_BH, "the absorbed mass must go to the BH, not to the reservoir"
    # legacy routing, explicitly selected
    c = make_sink(sim, uldm_cross_section_scale=a.uldm_cross_section_scale, uldm_kernel_sigma=sigma, uldm_to_reservoir=True)
    dM_c = c.accrete_from_uldm([Field(psi.copy())], DT)
    assert float(c.mass_bh[0]) == M_BH and abs(float(c.mass_res[0]) / dM_c - 1.0) < 1.0e-12


def check_multiple_fields():
    sim = make_sim()
    sigma = 1.0
    k1, psi1 = plane_wave(sim, mode=1, amplitude=np.sqrt(RHO0))
    k2, psi2 = plane_wave(sim, mode=3, amplitude=np.sqrt(0.25 * RHO0))
    fields = [Field(psi1.copy(), multiplicity=2), Field(psi2.copy(), multiplicity=1)]
    scale = scale_for(sim, M_BH, 1.0e-3, sigma)
    # area model: linear in the density, so the sum of the single-field results, with the density n^2 |psi|^2
    total = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma).accrete_from_uldm(fields, DT)
    one = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma).accrete_from_uldm(
        [Field(psi1.copy(), 2)], DT)
    two = make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=sigma).accrete_from_uldm([Field(psi2.copy(), 1)], DT)
    expected = scale * k0_of(sim, M_BH) * (4.0 * RHO0 + 0.25 * RHO0) * DT
    print(f"12 area, two fields (multiplicity 2 and 1): {total:.6e}, sum of single fields {one + two:.6e}, K (4 rho1 + rho2) dt {expected:.6e}")
    assert abs(total / (one + two) - 1.0) < 1.0e-6 and abs(total / expected - 1.0) < 1.0e-3
    assert abs(one / (scale * k0_of(sim, M_BH) * 4.0 * RHO0 * DT) - 1.0) < 1.0e-3        # n^2 enters the density
    # hui: every field has its own xi (its own relative speed)
    scale_h = scale_for(sim, M_BH, 1.0e-4, sigma) / hui_enhancement(2.0 * np.pi * sim.G * M_BH / (sim.h_bar_tilde * 0.5))
    total_h = make_sink(sim, uldm_cross_section_scale=scale_h, uldm_kernel_sigma=sigma, uldm_model="hui").accrete_from_uldm(
        [Field(psi1.copy(), 2), Field(psi2.copy(), 1)], DT)
    expected_h = sum(scale_h * k0_of(sim, M_BH) * rho * DT * hui_enhancement(2.0 * np.pi * sim.G * M_BH / (sim.h_bar_tilde * (sim.h_bar_tilde * k)))
                     for rho, k in ((4.0 * RHO0, k1), (0.25 * RHO0, k2)))
    print(f"12 hui, two fields: {total_h:.6e}, sum over fields K S(xi_f) rho_f dt {expected_h:.6e}")
    assert abs(total_h / expected_h - 1.0) < 1.0e-3


def check_resolution():
    sigma = 1.0                                   # fixed physical width: 1 kpc for every resolution
    results = {}
    for N in (16, 32, 64):
        sim = make_sim(N)
        x, y, z = [cp.asarray(g) for g in sim.grids]
        blob = cp.sqrt(RHO0) * cp.exp(-((x - 0.5) ** 2 + (y - 0.3) ** 2 + z ** 2) / (4.0 * 1.5 ** 2))       # rho ~ exp(-r^2 / (2 1.5^2))
        sink = make_sink(sim, positions=[(0.3, -0.2, 0.1)], uldm_cross_section_scale=scale_for(sim, M_BH, 1.0e-4, sigma),
                         uldm_kernel_sigma=sigma)
        results[N] = sink.accrete_from_uldm([Field(blob.astype(cp.complex128))], DT) / sink.uldm_cross_section_scale
    print("13 fixed physical width (sigma = 1 kpc): dM / scale = " + ", ".join(f"N={n}: {v:.8e}" for n, v in results.items()))
    d1, d2 = abs(results[16] / results[64] - 1.0), abs(results[32] / results[64] - 1.0)
    print(f"13 relative differences from N=64: N=16 {d1:.1e}, N=32 {d2:.1e}")
    assert d2 < 2.0e-3 and d2 < d1, "the absorbed mass must converge with resolution at fixed kernel width"


def main():
    check_kernel()
    check_damping_and_sum()
    check_weak_and_physical()
    check_plane_wave_momentum()
    check_effective_speed()
    check_zero_and_invalid()
    check_hui()
    check_bh_mass_sets_rate()
    check_multiple_fields()
    check_resolution()
    print("PASS: ULDM absorption model (summed rates, expm1, BH mass, normalised kernel, Hui closure; numerics only)")


if __name__ == "__main__":
    main()

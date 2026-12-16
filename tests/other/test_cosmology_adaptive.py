"""Run each adaptive test independently: python tests/other/test_cosmology_adaptive.py CASE."""
from itertools import groupby
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Propagator_Class import PARTICLE_FILTER_SIGMA
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions.adaptive_steps import AdaptiveSteps
from schronos.Functions.cosmology import Cosmology

AI, AF, L, DELTA = .25, 1., 50., 1e-3
K = 2*np.pi/L


def build(root, bg, *, particles=0, mixed=False, adaptive=None, fixed_steps=0, n=None):
    n = n or (32 if mixed else 64 if particles else 16)
    span = float(bg.tau(AF)-bg.tau(AI))
    time = {"total_time": span, "h": span/fixed_steps} if fixed_steps else {"adaptive": adaptive or AdaptiveSteps()}
    sim = Simulation_Class(1, [(0., L)], n, cosmology=(bg, AI, AF), output_root=root, **time)
    rho = 3*bg.Omega_m*bg.H0**2/(8*np.pi*sim.G)
    eps = 1e-5
    rate = AI*bg.H(AI)*(bg.D(AI+eps)-bg.D(AI-eps))/(2*eps*bg.D(AI))
    if particles:
        body = NBody(sim, particles, rho*L*(.5 if mixed else 1.))
        q = (cp.arange(particles)+.5)*L/particles
        displacement = -DELTA*cp.sin(K*q)/K
        body.positions[:, 0] = q + displacement
        body.velocities[:, 0] = AI**2*rate*displacement
        sim.add_baryons(body)
    if not particles or mixed:
        wave = Wave_vector_class(simulation=sim, packet_type="LHO", means=[0], st_deviations=[1],
                                 momenta=[0], spin=0, polarization_coefficients=[1.], polarization_phases=[0.])
        mode = np.cos(2*np.pi*np.arange(n)/n)
        phase = AI**2*rate*DELTA*mode/(K*K*sim.h_bar_tilde)
        wave.wave_vector[0].psi = np.sqrt(rho*(.5 if mixed else 1.)*(1+DELTA*mode))*np.exp(1j*phase)
        sim.add_wave_vector(wave)
    return sim, rho, rate


def quiet(call, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return call(*args, **kwargs)


def run(sim, save_every=10000):
    quiet(sim.evolve, save_every=save_every, diagnostics_every=10000)
    if sim.adaptive is not None:
        bg, _, af = sim.cosmology
        with (Path(sim.snapshot_directory)/"cosmology.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))[1:]
        assert float(rows[-1]["tau"]) == sim.adaptive_tau == bg.tau(af)
        assert float(rows[-1]["a"]) == af and sim.current_time == sim.total_time
        assert len(rows) == sim.current_step == len(sim.adaptive_history)
        ranges = []
        for limiter, group in groupby(rows, key=lambda row: row["limiter"]):
            steps = [int(row["step"]) for row in group]
            ranges.append((limiter, steps[0], steps[-1]))
        assert [float(row["h"]) for row in rows] == sim.adaptive_history
        assert np.all(np.diff(np.log([sim.cosmology[1]] + [float(row["a"]) for row in rows])) <= sim.adaptive.eps_a+1e-11)
        print("limiter and inclusive step range", ranges)


def amplitude(sim, rho):
    if sim.baryonic_matter:
        density = sim.baryonic_matter[0].deposit_to_grid()
        cic = np.sinc(1/sim.N)**2
    else:
        density = sim.wave_functions[0].calculate_density()
        cic = 1.
    mode = np.cos(2*np.pi*np.arange(sim.N)/sim.N)
    return float(2*np.mean((cp.asnumpy(density)/rho-1)*mode)/cic)


def ode(bg, rate, hbt, gravity=1.):
    def rhs(t, y):
        a = bg.a(t)
        freq = hbt**2*K**4/(4*a**4)-gravity*1.5*bg.Omega_m*bg.H0**2/a**3
        return y[1], -2*bg.H(a)*y[1]-freq*y[0]

    result = solve_ivp(rhs, (bg.t(AI), bg.t(AF)), [DELTA, DELTA*rate],
                       method="DOP853", rtol=1e-12, atol=1e-16)
    assert result.success
    return float(result.y[0, -1])


def growth(root, particles):
    for matter in (1., .3):
        bg = Cosmology(matter, H0=.07)
        sim, rho, rate = quiet(build, root, bg, particles=particles)
        run(sim)
        # The particles are Gaussian-shaped (width PARTICLE_FILTER_SIGMA dx, on source and receiver), so the gravity of the lowest
        # mode is reduced by the exactly known transfer W(K)^2 = exp(-(sigma K)^2).
        transfer = np.exp(-(PARTICLE_FILTER_SIGMA*K*L/sim.N)**2) if particles else 1.
        exact = ode(bg, rate, 0. if particles else sim.h_bar_tilde, transfer)
        error = abs(amplitude(sim, rho)/exact-1)
        print("growth", matter, sim.num_steps, "relative error", error)
        limit = ({1.: .0032, .3: .0024} if particles else {1.: .000155, .3: .000019})[matter]
        assert error < limit


def versus_fixed(root):
    bg = Cosmology(.3, H0=.07)
    sim, rho, _ = quiet(build, root, bg)
    run(sim)
    reference, _, _ = quiet(build, root, bg, fixed_steps=2*sim.num_steps)
    run(reference)
    error = abs(amplitude(sim, rho)/amplitude(reference, rho)-1)
    print("adaptive versus fixed", sim.num_steps, reference.num_steps, "relative difference", error)
    assert sim.num_steps < reference.num_steps and error < 1.46e-5

    sim, rho, _ = quiet(build, root, bg, particles=4096)
    run(sim)
    # A uniform step must honor the expansion cap near the endpoint as well.
    span = bg.tau(AF)-bg.tau(AI)
    late_step = bg.tau(AF)-bg.tau(AF*np.exp(-sim.adaptive.eps_a))
    fixed_steps = int(np.ceil(span/late_step))
    reference, _, _ = quiet(build, root, bg, particles=4096, fixed_steps=fixed_steps)
    run(reference)
    error = abs(amplitude(sim, rho)/amplitude(reference, rho)-1)
    print("particle adaptive versus fixed", sim.num_steps, reference.num_steps, "relative difference", error)
    assert sim.num_steps < reference.num_steps and error < 1.16e-4


def restart(root, particles, mixed=False):
    sim, _, _ = quiet(build, root, Cosmology(.3, H0=.07), particles=particles, mixed=mixed)
    run(sim, save_every=12)
    path = Path(sim.snapshot_directory)/"checkpoints/step_00000012/manifest.json"
    manifest = json.loads(path.read_text())
    output = Path(root)/"resumed"
    resumed = quiet(Simulation_Class.from_checkpoint, path, output_directory=output)
    assert resumed.current_step == 12
    assert resumed.adaptive_tau == manifest["adaptive_state"]["tau"]
    assert resumed.adaptive_scale_time == (manifest["adaptive_state"]["a"], manifest["adaptive_state"]["cosmic_time"])
    assert resumed.adaptive_history == sim.adaptive_history[:12]
    quiet(resumed.resume)
    assert resumed.current_step == sim.current_step and resumed.adaptive_tau == sim.adaptive_tau
    if particles:
        a, b = sim.baryonic_matter[0], resumed.baryonic_matter[0]
        errors = [float(cp.max(cp.abs(x-y))) for x, y in ((a.positions,b.positions), (a.velocities,b.velocities))]
        print("particle restart max absolute position, momentum differences", errors)
        if mixed:
            a, b = sim.wave_functions[0].psi, resumed.wave_functions[0].psi
            wave_error = float(cp.max(cp.abs(a-b))/cp.max(cp.abs(a)))
            print("mixed-restart relative wave difference", wave_error)
            assert errors[0] < 8.6e-14 and errors[1] < 1.02e-15 and wave_error < 3.0e-14
        else:
            assert errors[0] < 2.2e-14 and errors[1] < 3e-17
    else:
        assert resumed.adaptive_history == sim.adaptive_history
        assert np.array_equal(cp.asnumpy(sim.wave_functions[0].psi), cp.asnumpy(resumed.wave_functions[0].psi))
        print("wave restart bitwise", sim.current_step, "steps")


def limits(root):
    bg = Cosmology()
    start, stop = float(bg.tau(AI)), float(bg.tau(AF))
    cases = [
        ("expansion", AdaptiveSteps(), start, {}),
        ("kinetic", AdaptiveSteps(), start, {"hbt": 50.}),
        ("phase", AdaptiveSteps(), start, {"hbt": 1., "phi": 1e4}),
        ("courant", AdaptiveSteps(), start, {"speed": 100., "acceleration": 20.}),
        ("max_step", AdaptiveSteps(max_step=.001), start, {}),
        ("endpoint", AdaptiveSteps(), stop-.0001, {}),
    ]
    for expected, policy, tau, inputs in cases:
        end, name = policy.next_step(bg, tau, stop, AF, .5, **inputs)
        print(name, "step", end-tau)
        assert name == expected and tau < end <= stop
        assert np.log(bg.a_tau(end)/bg.a_tau(tau)) <= policy.eps_a+1e-11
        if name == "phase":
            assert bg.K(tau, end)*inputs["phi"] <= np.pi*(1+1e-10)
    for invalid in ({"eps_a": 0.}, {"phase_safety": np.nan}, {"kinetic_safety": 1.1},
                    {"cfl": -1.}, {"max_step": float("inf")}, {"cfl": True}):
        with np.testing.assert_raises(ValueError):
            AdaptiveSteps(**invalid)
    for bad in (Fluid, SinkNBody):
        sim, _, _ = quiet(build, root, bg)
        with np.testing.assert_raises(NotImplementedError):
            sim.add_baryons(object.__new__(bad))
    for options in ({"static_potential": lambda _: 0}, {"order_of_evolution": 4}, {"order_of_evolution": 6}):
        with np.testing.assert_raises(NotImplementedError):
            Simulation_Class(1, [(0., L)], 16, cosmology=(bg, AI, AF), adaptive=AdaptiveSteps(), **options)
    sim, _, _ = quiet(build, root, bg)
    sim.poisson_boundary = "isolated"
    with np.testing.assert_raises(NotImplementedError):
        sim.initialize_simulation()
    sim, _, _ = quiet(build, root, bg, fixed_steps=100)
    with np.testing.assert_raises(NotImplementedError):
        sim.resume()


def cost(_):
    n, repeats = 32, 500
    k = 2*np.pi*cp.fft.fftfreq(n, d=L/n)
    exponent = -.5j * 7.842780153469577 * (k[:, None, None]**2 + k[None, :, None]**2 + k[None, None, :]**2)
    psi = cp.ones((n, n, n), dtype=cp.complex128)
    def drift(propagator):
        return cp.fft.ifftn(cp.fft.fftn(psi) * propagator)
    drift(cp.exp(exponent*.01))
    cp.cuda.Stream.null.synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for i in range(repeats):
        fresh = cp.exp(exponent*(.01+i*1e-8))
    stop.record()
    stop.synchronize()
    rebuild_ms = cp.cuda.get_elapsed_time(start, stop)/repeats
    start.record()
    for _ in range(repeats):
        drift(fresh)
    stop.record()
    stop.synchronize()
    drift_ms = cp.cuda.get_elapsed_time(start, stop)/repeats
    print("32^3 CUDA event milliseconds per step, rebuild only, FFT drift only:", rebuild_ms, drift_ms)


def main(case):
    cases = {"wave": lambda folder: growth(folder, 0), "particles": lambda folder: growth(folder, 4096),
             "fixed": versus_fixed, "wave-restart": lambda folder: restart(folder, 0),
              "particle-restart": lambda folder: restart(folder, 4096),
             "mixed-restart": lambda folder: restart(folder, 512, mixed=True),
             "limits": limits, "cost": cost}
    start = perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        cases[case](folder)
    status = "BENCHMARK" if case == "cost" else "PASS"
    print(f"{status} {case} ({perf_counter()-start:.2f} s)")
    return status


if __name__ == "__main__":
    main(sys.argv[1])

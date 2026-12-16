"""V1 and V4. Compare the cosine coefficient with a cosmic-time ODE."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile

import cupy as cp
import numpy as np
from scipy.integrate import solve_ivp, quad

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions.cosmology import Cosmology


def run(c, n, steps, uniform=False, cold=False):
    ai, af, L = .25, 1., 50.
    k = 2*np.pi/L
    span = c.tau(af)-c.tau(ai)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sim = Simulation_Class(1, [(-L/2, L/2)], n, span, span/steps, cosmology=(c, ai, af),
                               m_s=2.5e-20 if cold else 2.5e-22, output_root=root)
        sim.strict_time_step = False
        w = Wave_vector_class(simulation=sim, packet_type="LHO", means=[0], st_deviations=[1],
                              momenta=[0], spin=0, polarization_coefficients=[1.], polarization_phases=[0.])
        rho = 3*c.H0**2*c.Omega_m/(8*np.pi*sim.G)
        mode = np.cos(2*np.pi*np.arange(n)/n)
        di = 0 if uniform else 1e-3
        eps = 1e-5
        rate = ai*c.H(ai)*(c.D(ai+eps)-c.D(ai-eps))/(2*eps*c.D(ai))
        # div p = -a^2 delta_dot, p = hbt grad phase
        phase = ai**2*rate*di*mode/(k*k*sim.h_bar_tilde)
        initial = np.sqrt(rho*(1+di*mode))*np.exp(1j*phase)
        w.wave_vector[0].psi = initial.copy()
        sim.add_wave_vector(w)
        if uniform:
            sim.evolve(save_every=steps, diagnostics_every=steps//2)
            final = cp.asnumpy(sim.wave_functions[0].psi)
            log = np.loadtxt(Path(sim.snapshot_directory)/"cosmology.csv", delimiter=",", skiprows=1)
            assert np.array_equal(log[:, 0], [0, steps//2, steps])
            assert np.allclose(log[:, 2], c.a_tau(log[:, 1]))
            assert np.allclose(log[:, 3], c.t(log[:, 2]))
            assert not list(Path(sim.snapshot_directory).glob("*checkpoint*"))
            phi = sim.propagator.compute_gravity_potential(cp.asarray(abs(final)**2))
            return float(max(abs(final/initial-1))), float(cp.max(cp.abs(phi)))

        # Repeat the production step without snapshot I/O for the refinement sweep.
        sim.initialize_simulation()
        waves = sim.wave_functions
        waves[0].psi = cp.asarray(waves[0].psi)
        ev = sim.evolution
        closing = []
        if n == 32 and steps == 16:
            # Density cannot see a phase-only closing kick. Capture the
            # synchronized diagnostic wave and the actual final kick.
            original = ev._kick_all_wave_functions
            def checked(waves, density, first, last):
                if last:
                    end = c.tau(ai) + (ev._step+1)*sim.h
                    weight = quad(c.a_tau, end-sim.h/2, end)[0]
                    phi = sim.propagator.compute_gravity_potential(density)
                    ref = cp.asnumpy(waves[0].psi) * np.exp(-1j*weight*cp.asnumpy(phi)/sim.h_bar_tilde)
                fields = original(waves, density, first, last)
                if last:
                    closing.append(float(np.max(np.abs(cp.asnumpy(waves[0].psi)/ref-1))))
                return fields
            ev._kick_all_wave_functions = checked
            ev.compute_total_energy = lambda *args: None
        for step in range(steps):
            ev._perform_evolution_step(waves, ev._compute_total_density(waves), step, False)
            if step == 0 and n == 32 and steps == 16:
                ev._log_energy_synchronised(waves, ev._compute_total_density(waves), sim.h, step)
        if n == 32 and steps == 16:
            print("Closing", closing, file=sys.__stdout__)
            assert len(closing) == 2 and np.all(np.asarray(closing) < 3.5e-16)
        final = cp.asnumpy(waves[0].psi)

    def rhs(t, y):
        a = c.a(t)
        freq = sim.h_bar_tilde**2*k**4/(4*a**4)-4*np.pi*sim.G*rho/a**3
        return y[1], -2*c.H(a)*y[1]-freq*y[0]

    sol = solve_ivp(rhs, (c.t(ai), c.t(af)), [di, di*rate], method="DOP853", rtol=1e-12, atol=1e-16)
    assert sol.success
    measured = 2*np.mean((abs(final)**2/rho-1)*mode)
    ref = di*c.D(af)/c.D(ai) if cold else sol.y[0, -1]
    return float(abs(measured/ref-1))


def check_guards():
    c = Cosmology()
    span = c.tau(1.) - c.tau(.5)
    def make(**kwargs):
        return Simulation_Class(1, [(-1., 1.)], 16, span, span/8, cosmology=(c, .5, 1.), **kwargs)

    for opts in (dict(use_sponge=True), dict(static_potential=lambda _: 0), dict(baryonic_model="gas"),
                 dict(sink_formation={}), dict(order_of_evolution=4), dict(order_of_evolution=6),
                 dict(use_units=False), dict(self_int_model=1), dict(self_int=True), dict(sim_units={"tUnits": "yr"})):
        with np.testing.assert_raises(NotImplementedError):
            make(**opts)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = make()
        for duration, h in ((span*1.001, span/8), (span, span/8.1), (span, 0.)):
            with np.testing.assert_raises(ValueError):
                Simulation_Class(1, [(-1., 1.)], 16, duration, h, cosmology=(c, .5, 1.))
        rounded = Simulation_Class(1, [(-1., 1.)], 16, float(np.nextafter(span, np.inf)), span/8,
                                   cosmology=(c, .5, 1.))
        assert rounded.total_time == span and rounded.num_steps == 8
        for call in (sim.resume, sim.enable_sink_particle_formation, lambda: sim.add_baryons([]),
                     lambda: sim.add_external_density(None), lambda: sim.start_new_segment(span),
                     lambda: setattr(sim, "use_sponge", True), lambda: sim.evolve(start_step=1)):
            with np.testing.assert_raises(NotImplementedError):
                call()


def main():
    check_guards()
    box = run(Cosmology(), 16, 8, uniform=True)
    print("V1", box)
    assert np.all(np.asarray(box) <= 1e-12)
    for m in (1., .3):
        c = Cosmology(m, H0=.07)
        errors = [run(c, 32, steps) for steps in (16, 32, 64)]
        slopes = np.log2(np.array(errors[:-1])/errors[1:])
        grid = [run(c, n, 64) for n in (16, 64)]
        cold = run(c, 32, 128, cold=True)
        print("V4", m, errors, slopes, grid, cold)
        limits = (7e-3, 1.76e-3, 4.4e-4) if m == 1 else (2.23e-3, 5.61e-4, 1.41e-4)
        assert np.all(np.array(errors) < limits)
        assert max(abs(slopes-2)) < (.014 if m == 1 else .04)
        assert max(grid) < limits[-1]
        assert cold < (3.3e-4 if m == 1 else 6.9e-4)
    print("PASS V1/V4")


if __name__ == "__main__":
    main()

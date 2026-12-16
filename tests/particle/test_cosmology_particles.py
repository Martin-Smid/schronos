"""V2/V2b. Quiet-start CIC growth with canonical momenta."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile

import cupy as cp
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Simulation_Class import Simulation_Class, Fluid, SinkNBody
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Wave_vector_class import Wave_vector_class
from schronos.Functions.cosmology import Cosmology


def run(c, n, count, steps, mixed=False, public=False):
    ai, di, L = .25, .001, 50.
    k = 2*np.pi/L
    span = c.tau(1.) - c.tau(ai)
    rate = ai*c.H(ai)*(c.D(ai+1e-5)-c.D(ai-1e-5))/(2e-5*c.D(ai))
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sim = Simulation_Class(1, [(0., L)], n, span, span/steps, cosmology=(c, ai, 1.),
                               m_s=2.5e-20, output_root=root)
        sim.strict_time_step = False
        rho = 3*c.H0**2*c.Omega_m/(8*np.pi*sim.G)
        mass = rho*L*(.5 if mixed else 1.)
        b = NBody(sim, count, mass)
        q = (cp.arange(count)+.5)*L/count
        disp = -di*cp.sin(k*q)/k
        b.positions[:, 0] = q + disp
        b.velocities[:, 0] = ai**2*rate*disp
        p0 = float(b.velocities.sum())
        norm = float(cp.abs(b.velocities).sum())
        sim.add_baryons(b)
        mode = np.cos(2*np.pi*np.arange(n)/n)
        if mixed:
            w = Wave_vector_class(simulation=sim, packet_type="LHO", means=[0], st_deviations=[1],
                                  momenta=[0], spin=0, polarization_coefficients=[1.], polarization_phases=[0.])
            phase = ai**2*rate*di*mode/(k*k*sim.h_bar_tilde)
            w.wave_vector[0].psi = np.sqrt(.5*rho*(1+di*mode))*np.exp(1j*phase)
            sim.add_wave_vector(w)
        if public:
            sim.evolve(save_every=steps, diagnostics_every=steps//2)
        else:
            sim.initialize_simulation()
            ev = sim.evolution
            waves = sim.wave_functions
            for j in range(steps):
                ev._perform_evolution_step(waves, ev._compute_total_density(waves), j, False)
        # Undo the fundamental CIC assignment window only on the particle field.
        amp = 2*np.mean((cp.asnumpy(b.deposit_to_grid())/rho-mass/(rho*L))*mode)/np.sinc(1/n)**2
        if mixed:
            amp += 2*np.mean((cp.asnumpy(sim.wave_functions[0].calculate_density())/rho-.5)*mode)
        momentum = abs(float(b.velocities.sum())-p0)/norm

    def rhs(t, y):
        a = c.a(t)
        return y[1], 1.5*c.Omega_m*c.H0**2*y[0]/a**3 - 2*c.H(a)*y[1]

    sol = solve_ivp(rhs, (c.t(ai), c.t(1.)), [di, di*rate], method="DOP853", rtol=1e-12, atol=1e-16)
    assert sol.success
    exact = di*c.D(1.)/c.D(ai)
    return float(abs(amp/sol.y[0, -1]-1)), momentum, float(abs(exact/sol.y[0, -1]-1))


def guards():
    c = Cosmology()
    span = c.tau(1.)-c.tau(.5)
    sim = Simulation_Class(1, [(0., 50.)], 16, span, span/8, cosmology=(c, .5, 1.))
    for cls in (Fluid, SinkNBody):
        with np.testing.assert_raises(NotImplementedError):
            sim.add_baryons(object.__new__(cls))
    sim.add_baryons([NBody(sim, 16, 1.)])
    with np.testing.assert_raises_regex(ValueError, "expected"):
        sim.initialize_simulation()
    sim.poisson_boundary = "isolated"
    with np.testing.assert_raises(NotImplementedError):
        sim.initialize_simulation()


def main():
    guards()
    for m in (1., .3):
        c = Cosmology(m, H0=.07)
        rows = [run(c, 1024, 16384, j) for j in (8, 16, 32)]
        grid = [run(c, n, 16384, 32) for n in (128, 512)]
        counts = [run(c, 1024, p, 32) for p in (1024, 4096)]
        mixed = run(c, 256, 4096, 32, True, public=True)
        slopes = np.log2(np.array(rows[:-1])[:, 0]/np.array(rows[1:])[:, 0])
        print(m, rows, slopes, grid, counts, mixed, flush=True)
        limits = [.024, .0061, .00154, .00225, .00157, .00154, .00154, .00173] if m == 1 else [
            .0157, .004, .00101, .00156, .00104, .00101, .00101, .00139]
        data = np.array(rows + grid + counts + [mixed])
        assert np.all(data[:, 0] < limits)
        assert np.all(data[:-1, 1] < 2.2e-15)
        assert np.all(data[:, 2] < 4.2e-11)
        assert max(abs(slopes-2)) < .086
    public = run(c, 128, 2048, 8, public=True)
    assert public[0] < .0162 and public[1] < 2.2e-15
    print("PASS V2/V2b")


if __name__ == "__main__":
    main()

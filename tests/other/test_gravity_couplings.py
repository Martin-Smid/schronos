"""Absolute Poisson mode and one-step responses of four coupled components to independent sources."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile

import numpy as np
from astropy import constants, units as u

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
G = constants.G.to_value("kpc3 / (Msun Gyr2)")
HB = (constants.hbar * constants.c**2 / (2.5e-22*u.eV)).to_value("kpc2 / Gyr")
N = 9  # no Nyquist planes
DX = 1.
RHO = 1.e6
M = 1.e8
SIGMA = 1.15
P = np.array([2.31, 3.4, 4.65])
S = np.array([5.7, 2.44, 6.1])
X = np.indices((N,)*3).reshape(3, -1).T
MODES = np.array([[1, 2, 0], [0, 1, -2], [2, -1, 1]])
PERT = np.cos(2*np.pi/N * (MODES @ X.T) + np.array([.25, .6, .9])[:, None])


def poisson_mode():
    import cupy as cp
    from schronos import Simulation_Class
    from schronos.Classes.Propagator_Class import Propagator_Class

    lengths = np.array([7., 11., 13.])
    sim = Simulation_Class(
        dim=3,
        boundaries=[(0., float(side)) for side in lengths],
        N=N,
        total_time=1e-4,
        h=1e-4,
    )
    prop = Propagator_Class(sim)
    k = 2*np.pi*np.array([1., -2., 3.])/lengths
    phase = (X @ (lengths/N*k)).reshape((N,)*3)
    phi = prop.compute_gravity_potential(cp.asarray(3+2*np.cos(phase)))
    amp = 8*np.pi*G / (k@k)
    tol = 100*np.finfo(float).eps*np.log2(N**3)
    np.testing.assert_allclose(phi.get(), -amp*np.cos(phase), atol=tol*amp, rtol=0.)
    assert abs(float(phi.mean())) < tol*amp
    for kj, grid in zip(k, prop.compute_force_grids_from_potential(phi), strict=True):
        np.testing.assert_allclose(grid.get(), -amp*kj*np.sin(phase), atol=tol*amp*abs(kj), rtol=0.)


def references():
    """Direct Fourier series. Each row is the derivative with respect to a source amplitude."""
    k = ((X+N//2) % N - N//2) * (2*np.pi/(N*DX))
    k2 = (k*k).sum(axis=1)
    basis = np.exp(1j*(X*DX @ k.T))
    cic = np.prod(np.maximum(1.-abs(X-P), 0.), axis=1)
    particle = (cic @ basis) * np.exp(-.5 * (.85*DX)**2 * k2)
    sink = np.exp(1j*(k @ (S*DX)) - .5*SIGMA**2*k2)
    sources = np.vstack([RHO*PERT @ basis.conj()/N**3,
                         M*np.array([particle, sink]).conj()/(N*DX)**3])
    sources[:, 0] = 0.
    k2[0] = 1.
    potential = -4*np.pi*G * sources/k2
    acc = -1j*potential[:, :, None]*k
    # Uniform probe wave, gas velocity, CIC receiver and extended sink receiver.
    return [np.real(potential @ basis.T),
            np.real(np.einsum("nk,skj->snj", basis, acc)),
            np.real(np.einsum("k,skj->sj", particle, acc)),
            np.real(np.einsum("k,skj->sj", sink, acc))]


def step(a, h, out):
    import cupy as cp
    from schronos import Simulation_Class, Baryons, Fluid, SinkNBody
    from schronos.Classes.Wave_function_class import Wave_function

    sim = Simulation_Class(
        dim=3,
        boundaries=[(0., N*DX)]*3,
        N=N,
        total_time=h,
        h=h,
        m_s=2.5e-22,
        output_root=out,
    )
    shape = (N,)*3
    for i, mult in enumerate((1, 2, 1)):
        wave = Wave_function(
            simulation=sim,
            packet_type="blank",
            means=[0.]*3,
            st_deviations=[1.]*3,
            momenta=[0.]*3,
        )
        wave.multiplicity = mult
        rho = RHO*(1+a[i]*PERT[i]) if i < 2 else np.full(N**3, RHO)
        wave.psi = cp.asarray(np.sqrt(rho).reshape(shape)/mult, dtype=cp.complex128)
        sim.wave_functions.append(wave)
    gas = Fluid(
        simulation=sim,
        rho=RHO*cp.asarray(1+a[2]*PERT[2].reshape(shape)),
        vx=cp.zeros(shape),
        vy=cp.zeros(shape),
        vz=cp.zeros(shape),
        cs=1.,
        gamma=5./3.,
    )
    gas.E.fill(RHO)  # uniform pressure, zero initial velocity: no hydro acceleration
    stars = Baryons(
        simulation=sim,
        N_particles=1,
        total_mass=float(M*(1+a[3])),
        init_profile="uniform",
    )
    stars.positions[:] = cp.asarray(P*DX)
    stars.velocities.fill(0.)
    sink = SinkNBody(
        simulation=sim,
        N_sinks=1,
        initial_masses=[float(M*(1+a[4]))],
        initial_positions=[S*DX],
        initial_velocities=[[0.]*3],
        softening_bh=SIGMA,
        smooth_force=True,
    )
    for system in (gas, stars, sink):
        sim.add_baryons(system)
    sim.initialize_simulation()
    ev = sim.evolution
    w = sim.wave_functions
    ev._evolve_order_2(w, ev._compute_total_density(w), True, True, False)
    return [-HB*np.angle(w[-1].psi.get()).ravel()/h,
            cp.stack(gas.vel, axis=-1).get().reshape(-1, 3)/h,
            stars.velocities.get()[0]/h, sink.velocities.get()[0]/h]


def main():
    poisson_mode()
    refs = references()
    with tempfile.TemporaryDirectory() as out:
        for i, direction in enumerate(np.vstack([np.eye(5), np.ones(5)])):
            history = []
            for h, delta in [(2e-6, .2), (1e-6, .2), (1e-6, .1)]:
                with redirect_stdout(io.StringIO()):
                    plus, minus = [step(sign*delta*direction, h, out) for sign in (1, -1)]
                history.append([(p-m)/(2*delta) for p, m in zip(plus, minus)])
            for ref, name, coarse, fine, best in zip(refs, ("wave", "gas", "particle", "sink"), *history):
                exact = np.tensordot(direction, ref, axes=1)
                # Own force vanishes. Normalize that null by the largest cross response.
                scale = np.linalg.norm(exact)
                if (i, name) in ((3, "particle"), (4, "sink")):
                    scale = np.max(np.linalg.norm(ref, axis=1))
                error = np.linalg.norm(best-exact)/scale
                budget = (np.linalg.norm(coarse-fine) + np.linalg.norm(fine-best)/3)/scale
                print(f"source {i} -> {name}: error {error:.3g}, refinement {budget:.3g}")
                # Both must resolve a 1% coupling defect with a factor-five margin.
                assert error < .002 and budget < .002
    print("PASS: absolute gravity and coupled one-step responses")
    return True


if __name__ == "__main__":
    main()

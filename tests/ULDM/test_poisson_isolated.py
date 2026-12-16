"""Test: isolated (free-space) Poisson solver, Simulation_Class.poisson_boundary = 'isolated' (Propagator_Class.solve_poisson).
Units of the code (use_units=True): kpc, Msun, Gyr, G = sim.G. Box L = 32 kpc (+-16), M = 1e9 Msun.
Checks
  1. default is 'periodic' and its Poisson solution is unchanged (equals the explicit periodic formula, bitwise); unsupported
     combinations raise ValueError (unknown value, sinks, sink formation, anisotropic cells).
  2. Gaussian sphere (sigma = 1 kpc; spectral convergence expected, the error is aliasing of the Gaussian), N = 32, 64, 128: potential vs the analytic -G M erf(r / (sqrt2 s)) / r, error relative to G M / s,
     must shrink with N; no additive constant is fitted (the isolated potential vanishes at infinity).
  3. Uniform sphere (R = 4 kpc): inside -G M (3 R^2 - r^2) / (2 R^3), outside -G M / r (N = 64, 128, error shrinks with N).
  4. Force (a = -grad Phi from compute_force_grids_from_potential) of a compact Gaussian (sigma = 1 kpc) at r = L/4 and L/3 on the x axis
     against G M / r^2: the isolated solver is within 1 %, the periodic one (images + mean subtraction) is off by several %.
  5. dim = 2 and dim = 1 Gaussians: force vs the analytic Gauss law (2D: 2 G M / r (1 - exp(-r^2 / 2 s^2)), 1D: 2 pi G M erf(x / (sqrt2 s)))."""
from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np
from scipy.special import erf

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

HALF, M = 16.0, 1.0e9
L = 2.0 * HALF
TOL_GAUSS = {32: 3e-4, 64: 1e-9, 128: 1e-9}     # measured (A100): 1.1e-4, 1.4e-12, 4e-16 (spectral convergence)
TOL_FORCE_ISO, MIN_FORCE_PERIODIC = 1e-2, 2e-2


def make_sim(N, boundary, dim=3, half=HALF):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(-half, half)] * dim, N=N, total_time=1.0, h=0.1, order_of_evolution=2, m_s=1e-22,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
        sim.poisson_boundary = boundary
        sim.initialize_simulation()
    return sim


def radius(sim):
    return cp.sqrt(sum(cp.asarray(g) ** 2 for g in sim.grids))


def gauss_density(r, s, dim=3):
    return M / ((2 * np.pi) ** (dim / 2) * s ** dim) * cp.exp(-r ** 2 / (2 * s ** 2))


def check_defaults_and_errors():
    sim = make_sim(32, "periodic")
    assert Simulation_Class.poisson_boundary == "periodic" and sim.propagator.poisson_boundary == "periodic"
    rho = gauss_density(radius(sim), 1.5)
    phi = sim.propagator.solve_poisson(rho)
    prop = sim.propagator
    rho_k = cp.fft.rfftn((rho - cp.mean(rho)).astype(cp.float64))
    ref_k = (-4 * cp.pi * prop.G * rho_k) / prop._poisson_denominator
    ref_k[prop._poisson_zero] = 0.0
    assert bool(cp.array_equal(phi, cp.fft.irfftn(ref_k, s=rho.shape))), "default Poisson solution changed"
    bad = {"unknown value": lambda: make_sim(16, "open"),
           "anisotropic cells": lambda: _anisotropic()}
    for name, call in bad.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"{name}: ValueError expected")
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-HALF, HALF)] * 3, N=16, total_time=1.0, h=0.1, m_s=1e-22, use_gravity=True)
        sim.poisson_boundary = "isolated"
    for name, call in {"sink": lambda: sim.add_baryons(SinkNBody(sim, 1, [1.0], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])),
                       "sink formation": lambda: sim.enable_sink_particle_formation(density_threshold=1.0)}.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"{name}: ValueError expected in isolated mode")
    print("defaults and ValueErrors ok")


def _anisotropic():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-HALF, HALF), (-HALF, HALF), (-2 * HALF, 2 * HALF)], N=16, total_time=1.0, h=0.1,
                               m_s=1e-22, use_gravity=True)
        sim.poisson_boundary = "isolated"
        sim.initialize_simulation()


def gauss_error(N, s=1.0):
    sim = make_sim(N, "isolated")
    G, r = float(sim.G), radius(sim)
    rho = gauss_density(r, s)
    rs = cp.maximum(r, 1e-12)
    exact = -G * M * cp.asarray(erf(cp.asnumpy(rs) / (np.sqrt(2) * s))) / rs
    exact = cp.where(r < 1e-12, -G * M * np.sqrt(2 / np.pi) / s, exact)
    phi = sim.propagator.solve_poisson(rho)
    assert phi.shape == rho.shape and phi.dtype == cp.float64
    return float(cp.max(cp.abs(phi - exact))) / (G * M / s), float(cp.sum(rho)) * sim.dV / M - 1


def sphere_error(N, R=4.0):
    sim = make_sim(N, "isolated")
    G, r = float(sim.G), radius(sim)
    rho = cp.where(r < R, 3 * M / (4 * np.pi * R ** 3), 0.0)
    exact = cp.where(r < R, -G * M * (3 * R ** 2 - r ** 2) / (2 * R ** 3), -G * M / cp.maximum(r, 1e-12))
    phi = sim.propagator.solve_poisson(rho)
    return float(cp.max(cp.abs(phi - exact))) / (G * M / R)


def force_error(boundary, N=64, s=1.0):
    """Relative error of the radial force at r = L/4 and L/3 on the +x axis, point at the grid index of the radius."""
    sim = make_sim(N, boundary)
    G = float(sim.G)
    rho = gauss_density(radius(sim), s)
    fx = sim.propagator.compute_force_grids_from_potential(sim.propagator.solve_poisson(rho))[0]
    out = []
    for frac in (4, 3):
        i = N // 2 + int(round(L / frac / sim.dx[0]))
        r = float(sim.grids[0][i, N // 2, N // 2])
        out.append(float(-fx[i, N // 2, N // 2]) / (G * M / r ** 2) - 1)       # a_x is negative (towards the centre)
    return out


def low_dim(dim):
    N = 128
    sim = make_sim(N, "isolated", dim=dim)
    G, r = float(sim.G), radius(sim)
    s = 2.0
    rho = gauss_density(r, s, dim)
    fx = sim.propagator.compute_force_grids_from_potential(sim.propagator.solve_poisson(rho))[0]
    x = cp.asarray(sim.grids[0])
    rr = cp.maximum(r, 1e-12)
    if dim == 2:
        exact = -2 * G * M * x / rr ** 2 * (1 - cp.exp(-r ** 2 / (2 * s ** 2)))
    else:
        exact = -2 * np.pi * G * M * cp.asarray(erf(cp.asnumpy(x) / (np.sqrt(2) * s)))
    return float(cp.max(cp.abs(fx - exact)) / cp.max(cp.abs(exact)))


def main():
    check_defaults_and_errors()
    print("Gaussian sphere, max |Phi - exact| / (G M / sigma) and mass error:")
    errs = {}
    for N in (32, 64, 128):
        errs[N], dm = gauss_error(N)
        print(f"  N={N:4d}: {errs[N]:.3e}   (grid mass / M - 1 = {dm:+.1e})")
        assert errs[N] < TOL_GAUSS[N], f"Gaussian potential error {errs[N]:.2e} at N={N}"
    assert errs[32] > 100 * errs[64], "potential error does not converge spectrally with N"
    sph = {N: sphere_error(N) for N in (64, 128)}
    print(f"uniform sphere: error N=64 {sph[64]:.3e}, N=128 {sph[128]:.3e}")
    assert sph[128] < 0.5 * sph[64] and sph[128] < 2e-2     # discontinuous density: first-order convergence
    iso, per = force_error("isolated"), force_error("periodic")
    print(f"force error at r = L/4, L/3: isolated {iso[0]:+.2e} {iso[1]:+.2e}, periodic {per[0]:+.2e} {per[1]:+.2e}")
    assert max(abs(e) for e in iso) < TOL_FORCE_ISO and min(abs(e) for e in per) > MIN_FORCE_PERIODIC
    for dim, tol in ((2, 1e-4), (1, 1e-4)):
        e = low_dim(dim)
        print(f"dim={dim}: max force error / max force = {e:.2e}")
        assert e < tol
    print("PASS")


if __name__ == "__main__":
    main()

"""Test: the evolution loop, the output files and the diagnostics work for dim = 1, 2, 3 (wave function, + gas, no particles / sinks).

  (a) free Gaussian packet, 1D / 2D / 3D (use_units=False: hbar = m = 1, no gravity): mass, momentum P = hbar k0 M and the logged total
      energy are conserved, K equals the analytic (k0^2 + d / (2 s^2)) M / 2 (psi ~ exp(-x^2 / 2 s^2)), the centre of mass moves with x0 + k0 t; the optional
      extra_diagnostics.csv (Evolution.log_extra_diagnostics) agrees; max_locations.txt has the header and columns of its dimension
      (the 3D format is unchanged: "# time, ix, iy, iz, x, y, z"),
  (b) harmonic oscillator, 1D / 2D (static_potential, no gravity): the logged energy is conserved and equals (d/2 + x0^2/2) omega,
  (c) Poisson in 1D / 2D: the potential and the energy W of a periodic cosine density against Phi_k = -4 pi G rho_k / k^2,
      W = -pi G A^2 V / k^2,
  (d) max-location and radial profile of a known Gaussian in 1D / 2D (profile against an independent NumPy minimum-image loop),
  (e) centre of mass across the periodic edge, angular momentum of the vortex (x + i y) exp(-r^2 / 4) (L_z = hbar M, 2D and 3D),
  (f) gas + wave function through Evolution in 1D and 2D: both masses conserved to rounding, energy log finite."""

from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import io
import shutil
import sys
import tempfile
import warnings

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Scribe_Class import MAX_LOCATIONS_HEADER
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

warnings.simplefilter("ignore")
GRID = {1: (128, 16.0), 2: (64, 16.0), 3: (32, 16.0)}     # N, box length


def build(root, dim, packet="gaussian", means=None, sigma=1.0, momenta=None, total_time=1.0, h=0.01, gravity=False,
          static_potential=None, units=False, N=None, L=None):
    n, box = GRID[dim]
    n, box = N or n, L or box
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(-box / 2, box / 2)] * dim, N=n, total_time=total_time, h=h, order_of_evolution=2,
                               use_gravity=gravity, use_units=units, static_potential=static_potential, output_root=root)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type=packet, means=means or [0.0] * dim,
                                              st_deviations=[sigma] * dim, momenta=momenta or [0.0] * dim, spin=0,
                                              polarization_coefficients=[1.0], polarization_phases=[0.0]))
    sim.strict_time_step = False     # h is chosen for the checks below (split-step is exact for the free packet), not for the k_max limit
    return sim


def density(wf):
    return cp.abs(cp.asarray(wf.psi)) ** 2


def energy_table(sim):
    path = Path(sim.evolution.scribe.snapshot_directory) / "energy.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    return np.atleast_1d(data)


def check_free_packet(root):
    k0, x0, sigma, T = 1.5, -1.0, 1.0, 1.0
    for dim in (1, 2, 3):
        sim = build(root, dim, means=[x0] + [0.0] * (dim - 1), sigma=sigma, momenta=[k0] + [0.0] * (dim - 1), total_time=T)
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
            sim.evolution.log_extra_diagnostics = True
            diag = sim.evolution.diagnostics
            mass0 = float(cp.sum(density(sim.wave_functions[0]))) * sim.dV
            p0 = diag.momentum_wave(sim.wave_functions)
            com0 = diag.center_of_mass(density(sim.wave_functions[0]))
            sim.evolve(save_every=50, diagnostics_every=10)
        wf = sim.wave_functions
        rho = density(wf[0])
        mass = float(cp.sum(rho)) * sim.dV
        p = diag.momentum_wave(wf)
        com = diag.center_of_mass(rho)
        assert abs(mass / mass0 - 1) < 1e-12, f"dim {dim}: mass {mass / mass0 - 1:.1e}"
        assert abs(p[0] / (k0 * mass0) - 1) < 1e-8, f"dim {dim}: P_x = {p[0]}, expected hbar k0 M = {k0 * mass0}"
        assert max(abs(c) for c in p[1:]) < 1e-12 * mass0 if dim > 1 else True, f"dim {dim}: transverse momentum {p[1:]}"
        assert abs(p[0] / p0[0] - 1) < 1e-12, f"dim {dim}: momentum changed {p[0] / p0[0] - 1:.1e}"
        assert abs(com0[0] - x0) < 1e-6 and abs(com[0] - (x0 + k0 * T)) < 1e-4, f"dim {dim}: COM {com0[0]} -> {com[0]}, expected {x0 + k0 * T}"
        assert max(abs(c) for c in com[1:]) < 1e-10 if dim > 1 else True, f"dim {dim}: COM transverse {com[1:]}"
        energy = energy_table(sim)
        E = energy["E_total"]
        k_analytic = 0.5 * (k0 ** 2 + dim / (2 * sigma ** 2)) * mass0   # psi ~ exp(-x^2 / 2 s^2): <k^2> = 1 / 2 s^2 per axis
        assert np.abs(E - E[0]).max() < 1e-12 * abs(E[0]), f"dim {dim}: energy drift {np.abs(E - E[0]).max() / abs(E[0]):.1e}"
        assert abs(E[0] / k_analytic - 1) < 1e-6, f"dim {dim}: K = {E[0]}, analytic {k_analytic}"
        # optional log: time, com_*, P_*, [L_*]
        extra = np.atleast_1d(np.genfromtxt(Path(sim.evolution.scribe.snapshot_directory) / "extra_diagnostics.csv", delimiter=",", names=True))
        assert abs(extra["com_x"][-1] - com[0]) < 1e-4 and abs(extra["P_x"][-1] / p[0] - 1) < 1e-12, f"dim {dim}: extra log"
        assert ("L_z" in extra.dtype.names) == (dim >= 2) and ("L_y" in extra.dtype.names) == (dim == 3), f"dim {dim}: columns {extra.dtype.names}"
        # max_locations.txt: dimension-dependent columns, the 3D format unchanged
        lines = (Path(sim.evolution.scribe.snapshot_directory) / "max_locations.txt").read_text().splitlines()
        assert len(lines) == 1 + sim.num_steps + 1, f"dim {dim}: {len(lines)} lines in max_locations.txt"
        assert lines[0] == {1: "# time, ix, x", 2: "# time, ix, iy, x, y", 3: MAX_LOCATIONS_HEADER.strip()}[dim], lines[0]
        fields = lines[-1].split(", ")
        assert len(fields) == 1 + 2 * dim, f"dim {dim}: row {lines[-1]}"
        ix = [int(i) for i in fields[1:1 + dim]]
        x_peak = float(fields[1 + dim])
        assert abs(x_peak - float(cp.asnumpy(sim.grids[0])[(ix[0],) + (0,) * (dim - 1)])) < 1e-8
        assert abs(x_peak - (x0 + k0 * T)) < sim.dx[0], f"dim {dim}: max location {x_peak}"
        print(f"free packet dim {dim}: dE/E {np.abs(E - E[0]).max() / abs(E[0]):.1e}, P_x/(k0 M) - 1 = {p[0] / (k0 * mass0) - 1:.1e}, "
              f"COM_x = {com[0]:.6f} (expected {x0 + k0 * T})")


def check_oscillator(root):
    omega, x0 = 1.0, 1.0
    for dim, n in ((1, 128), (2, 64)):
        sim = build(root, dim, packet="LHO", means=[x0] + [0.0] * (dim - 1), sigma=1.0, total_time=3.0, h=0.01, N=n,
                    static_potential=lambda s: 0.5 * omega ** 2 * sum(g ** 2 for g in s.grids))
        with redirect_stdout(io.StringIO()):
            sim.evolve(save_every=100, diagnostics_every=10)
        energy = energy_table(sim)["E_total"]
        expected = (dim / 2 + x0 ** 2 / 2) * omega
        drift = np.abs(energy - energy[0]).max()
        assert drift < 5e-5, f"oscillator dim {dim}: energy drift {drift:.1e}"
        assert abs(energy[0] / expected - 1) < 1e-8, f"oscillator dim {dim}: E = {energy[0]}, expected {expected}"
        print(f"oscillator dim {dim}: E = {energy[0]:.10f} (expected {expected}), drift {drift:.1e}")


def check_poisson(root):
    for dim in (1, 2):
        sim = build(root, dim, gravity=True, units=False, total_time=0.01, h=0.01)
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
        n, box = GRID[dim]
        G = float(sim.propagator.G)
        modes = [2, 1][:dim]
        k = [2 * np.pi * m / box for m in modes]
        phase = sum(kk * cp.asarray(g) for kk, g in zip(k, sim.grids))
        amplitude, background = 0.7, 2.0
        rho = background + amplitude * cp.cos(phase)
        phi = sim.propagator.compute_gravity_potential(rho, use_external=False)
        k2 = sum(kk ** 2 for kk in k)
        exact = -4 * np.pi * G * amplitude * cp.cos(phase) / k2
        err = float(cp.abs(phi - exact).max() / cp.abs(exact).max())
        W = float(sim.evolution.diagnostics._compute_potential_energy([], rho)[0])
        W_exact = -np.pi * G * amplitude ** 2 * box ** dim / k2
        assert err < 1e-12, f"Poisson dim {dim}: error {err:.1e}"
        assert abs(W / W_exact - 1) < 1e-12, f"W dim {dim}: {W} vs {W_exact}"
        print(f"Poisson dim {dim}: potential error {err:.1e}, W/W_exact - 1 = {W / W_exact - 1:.1e}")


def check_profile_and_max(root):
    for dim in (1, 2):
        sim = build(root, dim, gravity=False, total_time=0.01, h=0.01)
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
        n, box = GRID[dim]
        coords = [cp.asnumpy(g) for g in sim.grids]
        centre = (n // 2 + 5, n // 2 - 3)[:dim]
        r2 = sum((c - c[centre]) ** 2 for c in coords)
        rho = np.exp(-r2 / 2.0)
        found = sim.evolution._density_max_location(cp.asarray(rho))
        assert found == centre, f"dim {dim}: max location {found}, expected {centre}"
        bins_centres, avg = sim.evolution.diagnostics.compute_radial_profile(cp.asarray(rho), *centre, Nbins=250)
        r = np.sqrt(sum((lambda d: d - box * np.round(d / box))(c - c[centre]) ** 2 for c in coords)).ravel()
        from schronos.Classes.Diagnostics_Class import RADIAL_PROFILE_R_MIN
        edges = np.concatenate(([0.0], np.geomspace(RADIAL_PROFILE_R_MIN, 0.95 * 0.5 * box, 250)))
        index = np.searchsorted(edges, r) - 1
        index[r == 0.0] = 0
        ok = (index >= 0) & (index < 250)
        counts = np.bincount(index[ok], minlength=250)
        sums = np.bincount(index[ok], weights=rho.ravel()[ok], minlength=250)
        filled = counts > 0
        assert np.allclose(avg, sums[filled] / counts[filled], rtol=1e-12, atol=0), f"dim {dim}: radial profile differs from the NumPy loop"
        assert abs(float(avg[0]) - 1.0) < 1e-12 and float(bins_centres[0]) < 0.01, f"dim {dim}: centre bin {avg[0]}"
        # the profile follows exp(-r^2 / 2): the mean over a ring (1D: two cells) stays within the variation across the bin
        assert np.all(np.diff(avg[bins_centres > 0.5]) < 0), f"dim {dim}: profile of a Gaussian must decrease"
        print(f"max location / radial profile dim {dim}: ok ({len(avg)} bins)")


def check_vortex_and_com(root):
    for dim in (2, 3):
        sim = build(root, dim, gravity=False, total_time=0.01, h=0.01)
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
        diag = sim.evolution.diagnostics
        x, y = (cp.asarray(g) for g in sim.grids[:2])
        r2 = sum(cp.asarray(g) ** 2 for g in sim.grids)
        psi = (x + 1j * y) * cp.exp(-r2 / 4)
        psi = psi / cp.sqrt(cp.sum(cp.abs(psi) ** 2) * sim.dV)       # mass 1
        wf = SimpleNamespace(psi=psi, multiplicity=1)
        L = diag.angular_momentum_wave([wf])
        hbar = float(sim.h_bar_tilde)
        L_z = L if dim == 2 else L[2]
        assert abs(L_z / hbar - 1) < 1e-10, f"dim {dim}: L_z = {L_z}, expected hbar M = {hbar}"
        if dim == 3:
            assert abs(L[0]) < 1e-10 and abs(L[1]) < 1e-10, f"3D: L_x, L_y = {L[:2]}"
        assert max(abs(p) for p in diag.momentum_wave([wf])) < 1e-10, "the vortex has no net momentum"
        # centre of mass of a density that crosses the periodic edge: Gaussian at x = 7.5 wraps over L / 2 = 8
        shifted = cp.exp(-((cp.mod(x - 7.5 + 8.0, 16.0) - 8.0) ** 2 + (y - 1.0) ** 2) / 2.0)
        com = diag.center_of_mass(shifted)
        wrapped = (com[0] + 8.0) % 16.0 - 8.0
        assert abs(wrapped - 7.5) < 1e-6 and abs(com[1] - 1.0) < 1e-6, f"dim {dim}: periodic COM {com}"
        print(f"vortex dim {dim}: L_z/hbar - 1 = {L_z / hbar - 1:.1e}, periodic COM {wrapped:.8f}")
    try:
        build(root, 1)
        sim1 = build(root, 1)
        with redirect_stdout(io.StringIO()):
            sim1.initialize_simulation()
        sim1.evolution.diagnostics.angular_momentum_wave(sim1.wave_functions)
    except ValueError:
        pass
    else:
        raise AssertionError("angular momentum in 1D must raise ValueError")


def check_gas_and_wave(root):
    for dim, n in ((1, 64), (2, 32)):
        sim = build(root, dim, sigma=0.8, momenta=[1.0] + [0.0] * (dim - 1), total_time=0.04, h=0.002, gravity=True, N=n, L=10.0)
        g = [cp.asnumpy(x) for x in sim.grids]
        rho = 0.5 + np.exp(-sum((x - 1.0) ** 2 for x in g) / 2)
        zero = np.zeros_like(rho)
        gas = Fluid(simulation=sim, rho=rho, vx=zero, vy=zero, vz=zero, cs=1.0, gamma=5 / 3, cfl=0.4, name="gas")
        sim.add_baryons(gas)
        with redirect_stdout(io.StringIO()):
            sim.initialize_simulation()
            gas_mass0 = float(cp.sum(gas.rho)) * sim.dV
            wave_mass0 = float(cp.sum(density(sim.wave_functions[0]))) * sim.dV
            sim.evolve(save_every=10, diagnostics_every=5)
        gas_mass = float(cp.sum(gas.rho)) * sim.dV
        wave_mass = float(cp.sum(density(sim.wave_functions[0]))) * sim.dV
        assert abs(gas_mass / gas_mass0 - 1) < 1e-12, f"dim {dim}: gas mass {gas_mass / gas_mass0 - 1:.1e}"
        assert abs(wave_mass / wave_mass0 - 1) < 1e-12, f"dim {dim}: wave mass {wave_mass / wave_mass0 - 1:.1e}"
        energy = energy_table(sim)
        assert all(np.all(np.isfinite(energy[name])) for name in energy.dtype.names), f"dim {dim}: non-finite energy log"
        run = Path(sim.evolution.scribe.snapshot_directory)
        for name in ("max_locations.txt", "energy.csv"):
            assert (run / name).exists()
        assert np.load(next(run.glob("baryons_snapshot_at_time_*.npy"))).shape == (n,) * dim, "baryon snapshot shape"
        print(f"gas + wave dim {dim}: mass changes gas {gas_mass / gas_mass0 - 1:.1e}, wave {wave_mass / wave_mass0 - 1:.1e}")


def main():
    root = tempfile.mkdtemp(prefix="diag_dim_test_")
    try:
        check_free_packet(root)
        check_oscillator(root)
        check_poisson(root)
        check_profile_and_max(root)
        check_vortex_and_com(root)
        check_gas_and_wave(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS: evolution loop, output files and diagnostics (energy, momentum, centre of mass, angular momentum, profile) for dim = 1, 2, 3")


if __name__ == "__main__":
    main()

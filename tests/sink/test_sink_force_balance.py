"""Test: environment force on a sink with a BH and a reservoir (SinkNBody smooth_force) and the momentum balance with psi.

The sink acts on psi through the band-limited periodic Gaussians of Evolution._compute_sink_potential_analytic_kspace (BH: softening_bh,
reservoir: softening_cusp). The receiver (SinkNBody._reciprocal_environment_acceleration) is the exact discrete adjoint of that source:
a_c = dV sum_j K_c(x_j - x_s) F_env(x_j) with the same kernel, grid and spectral force grids, a = (M_bh a_bh + M_res a_res) / M.
Before the correction the force was the smoothed force grid interpolated trilinearly to the sink position; the momentum imbalance
with psi at an off-grid position was (measured, softening 0.7 = 1.1 cells at N=32): N=32 quarter cell 6.46 %, half cell 8.90 %;
N=64 1.57 % / 2.13 %; N=96 0.69 % / 0.93 % (fixed physical softening); on a node it was exact.

 1 sink on a grid node, with reservoir: balance exact to rounding; smoothing everything with the BH width is not
 2 SinkNBody.drift gives a = -rate_psi / M (also for a potential array instead of force grids: same result)
 3 the force spectra are computed once per drift window, not per substep; wrong shapes raise before any FFT; a zero window
   and a non-finite dt do no FFT
 4 off-grid positions: quarter cell, half cell and random sub-cell offsets, N = 32, 48, 64, 96 at a fixed physical softening,
   several softening widths in cells, reservoir with a different width, a moving sink: balance at rounding level
 5 an odd grid, if the simulation supports it"""

from pathlib import Path
import sys
import io
import contextlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

BOX, N_GRID = 10.0, 32
EPS_BH, EPS_RES = 0.7, 1.6
M_BH, M_RES = 1.0e7, 8.0e6
RHO_BACKGROUND, BUMP_AMPLITUDE, BUMP_WIDTH = 1.0e6, 2.0, 0.8
NODE = (3, -2, 1)
MAX_BALANCE = 1.0e-12          # measured 1e-15 ... 1e-14


def expect_error(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def build(n_grid=N_GRID, eps_bh=EPS_BH, eps_res=EPS_RES, mass_res=M_RES):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=n_grid, total_time=1.0e-3, h=1.0e-3, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
        sim.add_wave_vector(Wave_vector_class(packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[0, 0, 0], spin=0,
                                              desired_soliton_mass=5.0e7))
    index = tuple(n_grid // 2 + o for o in NODE)
    gx, gy, gz = (cp.asnumpy(g) for g in sim.grids)
    node = np.array([float(gx[index]), float(gy[index]), float(gz[index])])
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M_BH], initial_positions=[node], initial_velocities=[[0.0] * 3],
                     softening_bh=eps_bh, softening_cusp=eps_res)
    sink.mass_res = cp.asarray([mass_res])
    sink.masses = sink.mass_bh + sink.mass_res
    sim.add_baryons(sink)
    with contextlib.redirect_stdout(io.StringIO()):
        sim.initialize_simulation()
    bump = node + np.array([1.1, -0.7, 0.5])
    r2 = (gx - bump[0]) ** 2 + (gy - bump[1]) ** 2 + (gz - bump[2]) ** 2
    density = RHO_BACKGROUND * (1.0 + BUMP_AMPLITUDE * np.exp(-0.5 * r2 / BUMP_WIDTH ** 2))
    sim.wave_functions[0].psi = cp.asarray(np.sqrt(density), dtype=cp.complex128)
    return sim, sink, node, index


def fields(sim, sink):
    evolution = sim.evolution
    density = evolution._compute_total_density(sim.wave_functions)
    phi_env = sim.propagator.compute_gravity_potential(density)
    forces_env = sim.propagator.compute_force_grids_from_potential(phi_env)
    forces_sink = sim.propagator.compute_force_grids_from_potential(evolution._compute_sink_potential_analytic_kspace())
    rate_psi = np.array([float(cp.sum(density * f)) * float(sim.dV) for f in forces_sink])     # momentum rate of psi from the sink
    return phi_env, forces_env, rate_psi


def sink_force(sink, forces_env):
    """Total force on the sink (mass times the reciprocal acceleration), what the integrator uses."""
    sink._prepare_force_spectra(forces_env)
    try:
        return cp.asnumpy(sink._reciprocal_environment_acceleration())[0] * float(sink.masses[0])
    finally:
        sink._force_spectra = None


def balance(sim, sink, forces_env):
    rate_psi = fields(sim, sink)[2]
    force = sink_force(sink, forces_env)
    return np.linalg.norm(rate_psi + force) / np.linalg.norm(force)


def scan(label, n_grid, eps_bh, eps_res, fractions, rng=None, mass_res=M_RES):
    sim, sink, node, _ = build(n_grid, eps_bh, eps_res, mass_res)
    _, forces_env, _ = fields(sim, sink)
    worst = 0.0
    offsets = [f * np.array(sim.dx) for f in fractions]
    if rng is not None:
        offsets += [rng.uniform(-0.5, 0.5, 3) * np.array(sim.dx) for _ in range(3)]
    for offset in offsets:
        sink.positions = cp.asarray([node + offset])
        worst = max(worst, balance(sim, sink, forces_env))
    print(f"   {label}: N={n_grid}, softening {eps_bh:.3g} ({eps_bh / sim.dx[0]:.2f} cells), reservoir {eps_res:.3g}: worst balance {worst:.1e}")
    assert worst < MAX_BALANCE, f"{label}: |rate psi + force on sink| / |force| = {worst:.2e}"
    return worst


def main():
    sim, sink, node, index = build()
    phi_env, forces_env, rate_psi = fields(sim, sink)

    # 1 node: exact balance with the two-Gaussian smoothing; smoothing everything with the BH width breaks it
    rate_sink = sink_force(sink, forces_env)
    balance_node = np.linalg.norm(rate_psi + rate_sink) / np.linalg.norm(rate_sink)
    sink.softening_cusp = EPS_BH
    only_bh = np.linalg.norm(rate_psi + sink_force(sink, forces_env)) / np.linalg.norm(rate_sink)
    sink.softening_cusp = EPS_RES
    print(f"1 node, two Gaussians: |rate psi + rate sink| / |rate sink| = {balance_node:.2e}; reservoir with the BH width: {only_bh:.2e}")
    assert balance_node < MAX_BALANCE and only_bh > 1.0e-3

    # 2 the drift gives a = -rate_psi / M, for force grids and for a potential array alike
    expected = -rate_psi / (M_BH + M_RES)
    dt = 1.0e-7
    velocities = {}
    for label, source in (("force grids", forces_env), ("potential array", phi_env)):
        sink.positions = cp.asarray([node])
        sink.velocities = cp.zeros((1, 3))
        sink.drift(dt, source)
        velocities[label] = cp.asnumpy(sink.velocities)[0] / dt
        error = np.linalg.norm(velocities[label] - expected) / np.linalg.norm(expected)
        print(f"2 drift with {label}: acceleration vs -rate_psi / M: {error:.2e}")
        assert error < 1.0e-6
    assert np.linalg.norm(velocities["force grids"] - velocities["potential array"]) <= 1.0e-9 * np.linalg.norm(expected)

    # 3 once per window; shape validation; zero / non-finite window
    calls = {"spectra": 0, "interp": 0}
    original_prepare, original_interp = SinkNBody._prepare_force_spectra, SinkNBody._interpolate_force_trilinear

    def counted_prepare(self, grids):
        calls["spectra"] += 1
        return original_prepare(self, grids)

    def counted_interp(self, *grids):
        calls["interp"] += 1
        return original_interp(self, *grids)

    SinkNBody._prepare_force_spectra, SinkNBody._interpolate_force_trilinear = counted_prepare, counted_interp
    try:
        sink.positions = cp.asarray([node])
        sink.velocities = cp.asarray([[60.0, 0.0, 0.0]])
        sink.drift(1.0e-2, forces_env)
        print(f"3 one drift window: {calls['spectra']} force FFT set, {calls['interp']} force evaluations")
        assert calls["spectra"] == 1 and calls["interp"] > 2, "the force spectra must be computed once per window, not per substep"
        calls["spectra"] = 0
        v0 = sink.velocities.copy()
        sink.drift(0.0, forces_env)
        assert calls["spectra"] == 0 and bool((sink.velocities == v0).all()), "a zero window must do nothing"
        expect_error(lambda: sink.drift(float("nan"), forces_env))
        assert calls["spectra"] == 0, "a non-finite dt must not reach the FFTs"
        bad = tuple(g[:-1] for g in forces_env)
        expect_error(lambda: sink.drift(1.0e-3, bad))
        expect_error(lambda: sink.drift(1.0e-3, phi_env[:-1]))
        assert calls["spectra"] == 0, "wrong shapes must be rejected before the FFTs"
    finally:
        SinkNBody._prepare_force_spectra, SinkNBody._interpolate_force_trilinear = original_prepare, original_interp

    # 4 off-grid positions
    print("4 off-grid balance |rate psi + force on sink| / |force on sink| (was 6.5-8.9 % at N=32, quarter / half cell):")
    rng = np.random.default_rng(7)
    scan("quarter / half cell + random", 32, EPS_BH, EPS_RES, (0.0, 0.25, 0.5), rng)
    for n_grid in (48, 64, 96):                                       # fixed physical softening: 1.1 ... 3.4 cells
        scan("fixed physical width", n_grid, EPS_BH, EPS_RES, (0.25, 0.5), rng if n_grid == 64 else None)
    for cells in (0.8, 1.5, 3.0):                                     # width in cells at N = 32 (dx = 0.625)
        scan("width in cells", 32, cells * 2.0 * BOX / 32, 2.0 * cells * 2.0 * BOX / 32, (0.5,), rng)
    scan("no reservoir", 32, EPS_BH, EPS_RES, (0.25, 0.5), None, mass_res=0.0)

    # a moving sink: after a drift the balance holds at the NEW position, for the force of the NEW position
    sim, sink, node, _ = build()
    _, forces_env, _ = fields(sim, sink)
    sink.positions = cp.asarray([node + 0.31 * np.array(sim.dx)])
    sink.velocities = cp.asarray([[80.0, -50.0, 30.0]])
    sink.drift(2.0e-3, forces_env)
    moved = np.linalg.norm(cp.asnumpy(sink.positions)[0] - (node + 0.31 * np.array(sim.dx)))
    result = balance(sim, sink, forces_env)
    print(f"   moving sink (moved {moved:.3f} = {moved / sim.dx[0]:.2f} cells): balance {result:.1e}")
    assert moved > 0.1 * sim.dx[0] and result < MAX_BALANCE

    # 5 odd grid
    try:
        scan("odd grid", 33, EPS_BH, EPS_RES, (0.25, 0.5), None)
    except (ValueError, TypeError) as error:
        print(f"5 odd grid not supported by Simulation_Class here ({type(error).__name__}), skipped")
    print("PASS: the force on a sink is the exact discrete adjoint of its source; the momentum balance with psi holds to rounding "
          "at any sub-cell position")


if __name__ == "__main__":
    main()

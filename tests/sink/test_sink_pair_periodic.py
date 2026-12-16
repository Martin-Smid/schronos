"""Measurement: accuracy of the minimum-image + mean-density approximation of the sink-sink force in the periodic box
(SinkNBody._pair_accelerations with smooth_force = False) against the periodic Poisson solution that psi and the gas feel
(analytic Gaussian sink potential in k-space, spectral gradient).

Sink A (BH of width softening_bh) sits on a grid node, the test point B on another node at the displacement n * (1,0,0),
n * (1,1,0), n * (1,1,1) grid cells. Every reported separation r is the TRUE Euclidean distance (a displacement of n cells
per axis is r = n dx, sqrt(2) n dx, sqrt(3) n dx). The grid force at B is exact at a node (no interpolation). No Ewald sum is
used. Four numbers are kept apart:
  (i)   reference error: the grid reference at N against the one at 2N (same box and softening), relative |a_N - a_2N| / |a_2N|;
  (ii)  approximation error: |a_pair - a_ref| / |a_ref| of the force vector, a_ref from the 2N grid;
  (iii) angle between a_pair and a_ref (rad);
  (iv)  magnitude error ||a_pair| / |a_ref| - 1|.
Only the range where the approximation was measured is asserted."""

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

BOX, N_GRID, EPS, M_A = 8.0, 32, 0.4, 1.0e9
MAX_ERROR_UP_TO_QUARTER = 0.03          # measured vs the 2N reference: 1.4 % at true r = L / 4 (axis); the old 0.15 / 0.05 came from the N reference
MAX_ERROR_UP_TO_EIGHTH = 0.002          # (error 8.5 % / 3.2 % there, mostly the N = 32 reference); measured 3.9e-4 at true r = L / 8 (axis)


def reference(n_grid):
    """Simulation with n_grid cells, sink A at the central node and the grid force of its (analytic, periodic) potential."""
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=n_grid, total_time=1.0e-3, h=1.0e-3, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False)
        sim.add_wave_vector(Wave_vector_class(packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[0, 0, 0], spin=0,
                                              desired_soliton_mass=5.0e7))
    origin = np.array([float(cp.asnumpy(g)[n_grid // 2, n_grid // 2, n_grid // 2]) for g in sim.grids])
    sink_a = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M_A], initial_positions=[origin], initial_velocities=[[0.0] * 3],
                       softening_bh=EPS, smooth_force=False)
    sim.add_baryons(sink_a)
    with contextlib.redirect_stdout(io.StringIO()):
        sim.initialize_simulation()
    phi = sim.evolution._compute_sink_potential_analytic_kspace()
    return sim, origin, sim.propagator.compute_force_grids_from_potential(phi)


def grid_force(forces, n_grid, offset):
    return np.array([float(f[tuple(n_grid // 2 + offset)]) for f in forces])


def main():
    sim, origin, forces = reference(N_GRID)
    sim2, _, forces2 = reference(2 * N_GRID)
    dx = float(sim.dx[0])
    L = 2.0 * BOX
    print(f"pair force, minimum image + mean density vs periodic Poisson (L = {L:g}, dx = {dx:g}, softening {EPS}, reference grid "
          f"{2 * N_GRID}^3); r = true Euclidean distance")
    print("  direction   n   r/L    (i) ref N vs 2N  (ii) vector   (iii) angle   (iv) |a|")
    worst_eighth = worst_quarter = worst_ref = worst_angle = 0.0
    for direction in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        for n in (2, 3, 4, 6, 8, 10, 12, 14, 16):
            offset = np.array(direction) * n
            r = np.linalg.norm(offset) * dx
            if r > 0.5 * L * 1.0001 or any(N_GRID // 2 + offset >= N_GRID):
                continue
            a_grid = grid_force(forces, N_GRID, offset)
            a_ref = grid_force(forces2, 2 * N_GRID, 2 * offset)
            position = origin + offset * dx
            pair = SinkNBody(simulation=sim, N_sinks=2, initial_masses=[M_A, 1.0], initial_positions=[origin, position],
                             initial_velocities=[[0.0] * 3] * 2, softening_bh=EPS, smooth_force=False)
            a_pair = cp.asnumpy(pair._pair_accelerations())[1]
            norm_ref, norm_pair = np.linalg.norm(a_ref), np.linalg.norm(a_pair)
            err_ref = np.linalg.norm(a_grid - a_ref) / norm_ref
            err_vec = np.linalg.norm(a_pair - a_ref) / norm_ref
            err_mag = abs(norm_pair / norm_ref - 1.0)
            angle = np.arccos(np.clip(a_pair @ a_ref / (norm_pair * norm_ref), -1, 1))
            print(f"  {str(direction):10s} {n:3d}  {r / L:5.3f}  {err_ref:12.1e}  {err_vec:12.1e}  {angle:11.1e}  {err_mag:10.1e}")
            worst_ref = max(worst_ref, err_ref)
            worst_angle = max(worst_angle, angle)
            if r <= 0.25 * L * 1.0001:
                assert err_vec < MAX_ERROR_UP_TO_QUARTER and angle < MAX_ERROR_UP_TO_QUARTER
                worst_quarter = max(worst_quarter, err_mag)
            if r <= 0.125 * L * 1.0001:
                assert err_vec < MAX_ERROR_UP_TO_EIGHTH and angle < MAX_ERROR_UP_TO_EIGHTH
                worst_eighth = max(worst_eighth, err_mag)
    print(f"worst (i) reference error at N = {N_GRID}: {worst_ref:.1e}; worst angle (iii): {worst_angle:.1e} rad")
    print(f"worst (iv) error of |a| for true r <= L / 8: {worst_eighth:.2e}, for true r <= L / 4: {worst_quarter:.2e}")
    assert worst_eighth < MAX_ERROR_UP_TO_EIGHTH, "the periodic approximation is worse than measured at r = L / 8"
    assert worst_quarter < MAX_ERROR_UP_TO_QUARTER, "the periodic approximation is worse than measured"
    print("PASS (measurement): periodic mean-density approximation of the sink-sink force reported above; "
          "no claim beyond the measured range of true distances")


if __name__ == "__main__":
    main()

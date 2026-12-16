"""Check: bitwise cache reuse and compare batched contractions with direct Fourier sums."""
from pathlib import Path
import contextlib
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, extended_sink_spectrum
from schronos.Classes.Simulation_Class import Simulation_Class


def reference_acceleration(sink):
    """Original code of _reciprocal_environment_acceleration: spectra built on every call, one transfer per quantity."""
    kx, ky, kz = sink.simulation.k_space
    k2 = kx * kx + ky * ky + kz * kz
    eps_bh, eps_res = float(sink.softening_bh), float(sink.softening_cusp)
    need_res = eps_res != eps_bh and bool(cp.any(sink.mass_res > 0.0))
    g_bh = extended_sink_spectrum(k2, eps_bh)
    g_res = extended_sink_spectrum(k2, eps_res) if need_res else None
    low = [float(b[0]) for b in sink.simulation.boundaries]
    positions = cp.asnumpy(sink.positions)
    n_cells = float(sink._force_spectra[0].size)
    weight = cp.asnumpy(sink.mass_res / sink.masses)
    out = cp.zeros((sink.N, 3), dtype=cp.float64)
    for s in range(sink.N):
        phase = cp.exp(-1j * (kx * (positions[s, 0] - low[0]) + ky * (positions[s, 1] - low[1]) + kz * (positions[s, 2] - low[2])))
        base_bh = phase * g_bh
        base_res = phase * g_res if need_res else None
        for d, spectrum in enumerate(sink._force_spectra):
            a_bh = cp.real(cp.vdot(spectrum, base_bh)) / n_cells
            if need_res:
                a_res = cp.real(cp.vdot(spectrum, base_res)) / n_cells
                out[s, d] = a_bh + float(weight[s]) * (a_res - a_bh)
            else:
                out[s, d] = a_bh
    return out


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=16, total_time=0.01, h=1e-4)
        sim.initialize_simulation()
    cp.random.seed(3)
    rho = 1e3 * (1 + 0.3 * cp.random.rand(16, 16, 16))
    force_grids = sim.propagator.compute_force_grids_from_potential(sim.propagator.compute_gravity_potential(rho, use_external=False))
    sink = SinkNBody(sim, 2, [1e9, 5e8], [[0.3, -1.1, 2.2], [-4.0, 3.3, 0.7]], [[0, 0, 0]] * 2, softening_length=0.7, smooth_force=True)
    sink._prepare_force_spectra(force_grids)

    def check(label):
        warm = (sink._reciprocal_environment_acceleration(), sink.deposit_to_grid_smoothed())
        sink._spectrum_cache = None
        cold = (sink._reciprocal_environment_acceleration(), sink.deposit_to_grid_smoothed())
        for a, b, ref in zip(warm, cold, (reference_acceleration(sink), _smoothed_reference(sink))):
            assert cp.array_equal(a, b), f"{label}: stale cache"
            # The direct sum and GEMM accumulate modes in different orders.
            axis = 1 if ref.ndim == 2 else None  # one scale per sink, one for the density grid
            scale = cp.max(cp.abs(ref), axis=axis)
            error = cp.max(cp.abs(a - ref), axis=axis)
            assert bool(cp.all(error <= 64 * np.finfo(float).eps * scale)), label

    check("no reservoir")
    sink.mass_res = cp.asarray([4e8, 0.0])
    sink.masses = sink.mass_bh + sink.mass_res
    check("reservoir on one sink")
    sink.softening_bh, sink.softening_cusp = 0.9, 2.0
    check("changed softening lengths")
    sink.softening_cusp = sink.softening_bh
    check("equal softening lengths")
    print("PASS: bitwise cache reuse and agreement with direct Fourier sums")


def _smoothed_reference(sink):
    kx, ky, kz = sink.simulation.k_space
    k2 = kx * kx + ky * ky + kz * kz
    low = [float(b[0]) for b in sink.simulation.boundaries]
    dV = float(sink.simulation.dV)
    rho_k = cp.zeros(k2.shape, dtype=cp.complex128)
    gaussians = [(cp.asnumpy(sink.mass_bh), extended_sink_spectrum(k2, float(sink.softening_bh))),
                 (cp.asnumpy(sink.mass_res), extended_sink_spectrum(k2, float(sink.softening_cusp)))]
    for s, pos in enumerate(cp.asnumpy(sink.positions)):
        phase = cp.exp(-1j * (kx * (pos[0] - low[0]) + ky * (pos[1] - low[1]) + kz * (pos[2] - low[2])))
        for masses, g in gaussians:
            if masses[s] != 0.0:
                rho_k += (masses[s] / dV) * phase * g
    return cp.fft.ifftn(rho_k).real.astype(cp.float64)


if __name__ == "__main__":
    main()

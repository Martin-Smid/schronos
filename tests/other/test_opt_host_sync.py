"""Check: exact Poisson zero index and repeatable sink potential within roundoff of direct Fourier sums."""
from pathlib import Path
import contextlib
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, extended_sink_spectrum
from schronos.Classes.Simulation_Class import Simulation_Class


def reference_sink_potential(ev, sink_sys):
    """The original loop of _compute_sink_potential_analytic_kspace for one sink system (no cache, mask for k = 0)."""
    sim = ev.simulation
    kx, ky, kz = (list(ev.propagator.k_space) + [0.0, 0.0])[:3]
    k2 = kx * kx + ky * ky + kz * kz
    mask0 = k2 == 0
    phi_k_total = cp.zeros_like(k2, dtype=cp.complex128)
    soft = (lambda eps: extended_sink_spectrum(k2, eps)) if sink_sys.smooth_force else (lambda eps: cp.exp(-0.5 * (cp.sqrt(k2) * eps) ** 2))
    soft_bh, soft_cusp = soft(float(sink_sys.softening_bh)), soft(float(sink_sys.softening_cusp))
    for mbh, mres, pos in zip(cp.asnumpy(sink_sys.mass_bh), cp.asnumpy(sink_sys.mass_res), cp.asnumpy(sink_sys.positions)):
        lo = [float(b[0]) for b in sim.boundaries] + [0.0, 0.0]
        xs, ys, zs = float(pos[0]) - lo[0], float(pos[1]) - lo[1], float(pos[2]) - lo[2]
        phase = cp.exp(-1j * (kx * xs + ky * ys + kz * zs))
        if mbh != 0.0:
            phi_k_total += (-4.0 * cp.pi * ev.propagator.G) * ((mbh / sim.dV) * phase * soft_bh) / k2
        if mres != 0.0:
            phi_k_total += (-4.0 * cp.pi * ev.propagator.G) * ((mres / sim.dV) * phase * soft_cusp) / k2
    phi_k_total[mask0] = 0.0 + 0.0j
    return cp.fft.ifftn(phi_k_total).real.astype(cp.float64)


def main():
    for dim, n in ((3, 16), (3, 15), (2, 16)):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=dim, boundaries=[(-10, 10)] * dim, N=n, total_time=0.01, h=1e-4)
            sim.initialize_simulation()
        prop = sim.propagator
        zero = prop._poisson_zero
        assert prop._poisson_zero_index == (0,) * zero.ndim and int(zero.sum()) == 1 and bool(zero[(0,) * zero.ndim]), (
            f"dim {dim} N {n}: k = 0 index {prop._poisson_zero_index}")
        for smooth in ((True, False) if dim == 3 else ()):
            positions = [[0.3, -1.1, 2.2], [-4.0, 3.3, 0.7]]
            sink = SinkNBody(sim, 2, [1e9, 5e8], positions, [[0, 0, 0]] * 2, softening_length=0.7, smooth_force=smooth)
            sink.mass_res = cp.asarray([4e8, 0.0])
            sink.masses = sink.mass_bh + sink.mass_res
            sim.baryonic_matter = [sink]
            new = sim.evolution._compute_sink_potential_analytic_kspace()
            ref = reference_sink_potential(sim.evolution, sink)
            assert cp.array_equal(new, sim.evolution._compute_sink_potential_analytic_kspace())
            # A single potential grid sums all sinks. Factoring the phase changes rounding.
            err = float(cp.abs(new - ref).max())
            scale = float(cp.abs(ref).max())
            assert err <= 16 * cp.finfo(cp.float64).eps * scale, f"N={n}, smooth={smooth}: {err} of {scale}"
    print("PASS: exact zero index, repeatable potential and direct Fourier reference")

if __name__ == "__main__":
    main()

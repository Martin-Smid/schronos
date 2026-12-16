"""Timing and GPU memory of the periodic and isolated Poisson solves (N = 64, 128, 256, dim 3).
Run:  python tests/ULDM/bench_isolated_poisson.py   (prints a table; nothing is asserted)"""
from pathlib import Path
import sys, io, contextlib, time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
from schronos.Classes.Simulation_Class import Simulation_Class


def bench(N, boundary, reps=10):
    cp.get_default_memory_pool().free_all_blocks()
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-16, 16)] * 3, N=N, total_time=1.0, h=0.1, m_s=1e-22, use_gravity=True)
        sim.poisson_boundary = boundary
        sim.initialize_simulation()
    rho = cp.exp(-sum(cp.asarray(g) ** 2 for g in sim.grids) / 8.0)
    prop = sim.propagator
    prop.solve_poisson(rho)                                    # first call builds and caches the Green's function
    cp.cuda.Stream.null.synchronize()
    base = cp.get_default_memory_pool().used_bytes()           # arrays kept alive: rho, the grids, the cached kernel
    t0 = time.perf_counter()
    for _ in range(reps):
        prop.solve_poisson(rho)
    cp.cuda.Stream.null.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3, base / 2 ** 30, cp.get_default_memory_pool().total_bytes() / 2 ** 30


def main():
    print(f"{'N':>5} {'mode':>9} {'ms/solve':>10} {'kept GiB':>9} {'pool peak GiB':>14}")
    for N in (64, 128, 256):
        for boundary in ("periodic", "isolated"):
            ms, kept, pool = bench(N, boundary)
            print(f"{N:5d} {boundary:>9} {ms:10.2f} {kept:9.2f} {pool:14.2f}")


if __name__ == "__main__":
    main()

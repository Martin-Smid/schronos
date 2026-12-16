"""Cost of the Gaussian particle filter in the production solver: wave function + Baryons, per-step time and GPU pool size.

'old' is the same code with the filter switched off by monkey-patching (no particle filter, no filtered force grids), i.e. the previous
operator (the ForceGrids wrapper only wraps the same tuple). The time is that of the production step (Evolution._perform_evolution_step
plus the density the main loop recomputes after it), median of REPEATS blocks of STEPS steps after WARMUP steps, with GPU synchronisation, no
diagnostics, no saving; the FFT calls of one step are counted by wrapping cp.fft. Peak = size of the CuPy memory pool after the run.
Each version runs in its own process (fresh memory pool): python study_particle_filter_cost.py old|new [OUTPUT.csv] [N ...]"""
import contextlib
import csv
import io
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter

import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

BOX, H, REPEATS, STEPS, WARMUP = 20., 1e-7, 7, 20, 5


def build(n, particles, root, extra=None, waves=True):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-BOX, BOX)] * 3,
            N=n,
            total_time=1e6 * H,
            h=H,
            order_of_evolution=2,
            use_gravity=True,
            use_units=True,
            use_sponge=False,
            self_int=False,
            save_max_vals=False,
            m_s=2.5e-22,
            output_root=root,
        )
        if waves:
            sim.add_wave_vector(Wave_vector_class(
                packet_type="schronos/solitons/GroundState(1).dat",
                means=[0, 0, 0],
                st_deviations=[0.5, 0.5, 0.5],
                simulation=sim,
                mass=1,
                omega=1,
                momenta=[0, 0, 0],
                spin=0,
                desired_soliton_mass=1e9,
            ))
        if extra == "fluid":
            from schronos.Classes.Nbody_classes.Fluid import Fluid
            ones = cp.ones((n,) * 3)
            sim.add_baryons(Fluid(simulation=sim, rho=1e-3 * ones, vx=0 * ones, vy=0 * ones, vz=0 * ones, cs=1., tcool=None))
        if extra == "sink":
            from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
            sim.add_baryons(SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e9], initial_positions=[[1.0, 0.5, -0.5]],
                                      initial_velocities=[[0.0, 0.0, 0.0]]))
        if particles:
            cp.random.seed(1)
            sim.add_baryons(Baryons(
                simulation=sim,
                N_particles=particles,
                total_mass=1e8,
                init_profile="uniform",
            ))
        sim.initialize_simulation()
    return sim


def per_step(n, particles, root, extra=None, waves=True):
    """Median over REPEATS of the time per step of the production step (Evolution._perform_evolution_step plus the density that the main
    loop recomputes after it), with synchronisation, after a warm-up of WARMUP steps; and the peak of the CuPy memory pool."""
    sim = build(n, particles, root, extra, waves)
    ev, waves = sim.evolution, sim.wave_functions
    ev.num_steps = 10 ** 6
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    rho = ev._compute_total_density(waves)
    step, times = 0, []
    with contextlib.redirect_stdout(io.StringIO()):
        for block in range(REPEATS + 1):
            cp.cuda.Stream.null.synchronize()
            start = perf_counter()
            for _ in range(WARMUP if block == 0 else STEPS):
                waves = ev._perform_evolution_step(waves, rho, step + 1, False)
                rho = ev._compute_total_density(waves)
                step += 1
            cp.cuda.Stream.null.synchronize()
            if block:
                times.append((perf_counter() - start) / STEPS)
    peak = pool.total_bytes() / 2 ** 20
    calls = {}
    saved = {name: getattr(cp.fft, name) for name in ("rfftn", "irfftn", "fftn", "ifftn")}
    for name, function in saved.items():
        setattr(cp.fft, name, lambda *a, _f=function, _n=name, **k: (calls.__setitem__(_n, calls.get(_n, 0) + 1), _f(*a, **k))[1])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            waves = ev._perform_evolution_step(waves, rho, step + 1, False)
            ev._compute_total_density(waves)
    finally:
        for name, function in saved.items():
            setattr(cp.fft, name, function)
    del sim, ev, waves, rho
    pool.free_all_blocks()
    return statistics.median(times) * 1e3, peak, (max(times) - min(times)) / statistics.median(times), " ".join(f"{k}={v}" for k, v in sorted(calls.items()))


def main(version, out, sizes):
    rows = []
    if version == "old":
        Propagator_Class._has_particles = lambda self: False
        Propagator_Class.smooth_particle_density = lambda self, d: sum(list(d)[1:], list(d)[0]) if d else None
    with tempfile.TemporaryDirectory() as root:
        for n in sizes:
            for label, particles, extra, waves in (("wave only", 0, None, True), ("wave + 1e5 Baryons", 100000, None, True),
                                                   ("Baryons only", 100000, None, False), ("wave + Baryons + Fluid", 100000, "fluid", True),
                                                   ("wave + Baryons + sink", 100000, "sink", True)):
                try:
                    ms, peak, spread, calls = per_step(n, particles, root, extra, waves)
                except cp.cuda.memory.OutOfMemoryError:
                    print(f"N={n} {label} {version}: out of GPU memory", flush=True)
                    cp.get_default_memory_pool().free_all_blocks()
                    continue
                rows.append((n, label, version, ms, peak, spread, calls))
                print(f"{version} N={n:4d} {label:24s} {ms:8.2f} ms/step  pool {peak:7.0f} MiB  block spread {100 * spread:3.0f} %  FFT calls per step: {calls}", flush=True)
    if out:
        with open(out, "w", newline="") as stream:
            csv.writer(stream).writerows([("N", "case", "version", "ms_per_step", "pool_MiB", "block_spread", "fft_calls_per_step")] + rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, [int(a) for a in sys.argv[3:]] or [64, 128, 256])

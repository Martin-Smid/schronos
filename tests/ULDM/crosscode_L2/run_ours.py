"""Cross-code L2 benchmark, OUR solver (cupy, KDK split step, order 2 and 4). Run from the repository root:
    python tests/ULDM/crosscode_L2/run_ours.py <problem> [max_wall_min]
Runs every job of l2_common.jobs(problem, "ours") whose output does not exist yet; the initial psi0 is read from make_ic.py output and
injected after initialize_simulation (the dummy Gaussian only gives the simulation a wave function). Only the FINAL state is kept
(the closing half kick is applied by the code at the last step). Output: results/crosscode_L2_fixed_ic/out/ours_<problem>_N<N>_s<steps>_o<order>.npz
(psi_final complex128, h, steps, wall). Simulation output folders are written under results/crosscode_L2_fixed_ic/runs/ and deleted."""
import os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import cupy as cp
import l2_common as C

os.chdir(C.ROOT)
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def run_one(problem, N, steps, order):
    meta, psi0 = C.load_ic_meta(problem, N)
    T = float(meta["T"])
    h = T / steps
    sim = Simulation_Class(dim=3, boundaries=[(-C.L / 2, C.L / 2)] * 3, N=N, total_time=steps * h, h=h, order_of_evolution=order,
                           use_gravity=True, m_s=C.M_EV, use_sponge=False, self_int=False, output_root=str(C.RUNDIR))
    sim.strict_time_step = False
    assert abs(float(sim.h_bar_tilde) - float(meta["hbt"])) < 1e-12 and abs(float(sim.G) / float(meta["G"]) - 1) < 1e-12
    sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[1.0] * 3,
                                          momenta=[0, 0, 0], mass=1, omega=1, spin=0))
    sim.initialize_simulation()
    sim.wave_functions[0].psi = cp.asarray(psi0)
    assert sim.num_steps == steps, (sim.num_steps, steps)
    t0 = time.time()
    sim.evolve(save_every=steps, diagnostics_every=steps)
    wall = time.time() - t0
    psi = cp.asnumpy(sim.wave_functions[0].psi).astype(np.complex128)
    shutil.rmtree(sim.snapshot_directory, ignore_errors=True)
    return psi, h, wall


if __name__ == "__main__":
    problem = sys.argv[1]
    budget = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 1e9
    t_start = time.time()
    for N, steps, order, mode in C.jobs(problem, "ours"):
        out = C.OUTDIR / (C.run_name("ours", problem, N, steps, order, mode) + ".npz")
        if out.exists():
            continue
        if time.time() - t_start > budget:
            print("time budget exhausted, stopping", flush=True)
            break
        psi, h, wall = run_one(problem, N, steps, order)
        np.savez(out, psi=psi, h=h, steps=steps, order=order, N=N, wall=wall)
        print(f"ours {problem} N={N} steps={steps} order={order} h={h:.4g}: wall {wall:.1f} s", flush=True)

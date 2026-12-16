"""Cross-code L2 benchmark, JAXION side (jaxion 0.0.13, float64, library unmodified; only the `constants` dict is overridden).
Run with the jaxion venv (clean LD_LIBRARY_PATH) from the repository root:
    ~/venvs/jaxion_a100/bin/python tests/ULDM/crosscode_L2/run_jaxion.py <problem>
mode matched: G and hbar/m equal to OUR values, time unit = Gyr, so differences come from the algorithms only (jaxion: unmerged KDK,
its own FFT Poisson, no dealiasing, k = 0 removed). mode native (one job per non-analytic problem): jaxion's own constants (G ~3.5e-4 higher).
Output: results/crosscode_L2_fixed_ic/out/jaxion_<problem>_N<N>_s<steps>_o2[_native].npz (psi_final, h, steps, wall incl. JIT compile)."""
import os, sys, time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import jaxion  # noqa: E402
from jaxion.constants import constants  # noqa: E402
import l2_common as C  # noqa: E402

GYR_PER_TU = 3.0856775814913673e16 / 3.15576e16        # kpc / (km/s) in Gyr: jaxion's native time unit


def run_one(problem, N, steps, mode):
    meta, psi0 = C.load_ic_meta(problem, N)
    T, hbt, G = float(meta["T"]), float(meta["hbt"]), float(meta["G"])
    H = T / steps
    m22 = C.M_EV / 1e-22
    m_ax = m22 * 1e-22 * constants["electron_volt"] / constants["speed_of_light"] ** 2
    if mode == "matched":
        constants["gravitational_constant"] = G
        constants["reduced_planck_constant"] = m_ax * hbt
        tu = 1.0
    else:
        tu = GYR_PER_TU
    dt, dx = H / tu, C.L / N
    cfg = {"domain": {"box_size": C.L, "resolution_multiplier": N // 32}, "output": {"save": False, "num_checkpoints": 1},
           "quantum": {"m_22": m22}, "physics": {"gravity": True}}
    base = jaxion.Simulation(cfg)
    safety = dt / (float(base.m_per_hbar) / 6.0 * dx * dx)           # jaxion: dt = safety * (m/hbar / 6) dx^2
    cfg["time"] = {"end": steps * dt, "safety_factor": safety}
    sim = jaxion.Simulation(cfg)
    assert sim.nt == steps, (sim.nt, steps)
    sim.state["psi"] = jnp.asarray(psi0)
    t0 = time.time()
    sim.run()
    jax.block_until_ready(sim.state["psi"])
    wall = time.time() - t0
    return np.asarray(sim.state["psi"], dtype=np.complex128), H, wall


if __name__ == "__main__":
    problem = sys.argv[1]
    print("devices", jax.devices(), flush=True)
    for N, steps, order, mode in C.jobs(problem, "jaxion"):
        out = C.OUTDIR / (C.run_name("jaxion", problem, N, steps, order, mode) + ".npz")
        if out.exists():
            continue
        psi, h, wall = run_one(problem, N, steps, mode)
        np.savez(out, psi=psi, h=h, steps=steps, order=2, N=N, wall=wall)
        print(f"jaxion {problem} N={N} steps={steps} mode={mode}: wall {wall:.1f} s", flush=True)

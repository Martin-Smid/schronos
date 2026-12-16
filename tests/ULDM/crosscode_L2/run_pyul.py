"""Cross-code L2 benchmark, PyUltraLight side (CPU, pyfftw / numexpr; PyUltraLight commit f80c1f22 with the two small fixes of
`PyUltraLight_win.py`: ':' -> '-' in the output folder name and np.pi written as a number inside numexpr strings; physics untouched).
Run with the PyUL venv:  python -I tests/ULDM/crosscode_L2/run_pyul.py <problem> [threads]
Environment: PYUL_SRC = directory with the PyUL sources ('Soliton Profile Files/initial_f.npy' is read relative to it) and
PYUL_PATCHED = directory with PyUltraLight_win.py.
Unit map: L0 = 1 kpc, t' = t hbt / L0^2, psi' = sqrt(G) psi / hbt (PyUL: hbar = m = G = 1).
Our psi0 replaces PyUL's soliton painter; time stepping, Poisson and kinetic step are PyUL code. PyUL has no gravity switch (the gauss
problem therefore carries a negligible mass instead). The step count is forced to exactly `steps` (PyUL rounds it): checked below.
Output: results/crosscode_L2_fixed_ic/out/pyul_<problem>_N<N>_s<steps>_o2.npz (psi_final in OUR units, h, steps, wall)."""
import contextlib, io, os, shutil, sys, time, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import l2_common as C

if not all(os.environ.get(key) for key in ("PYUL_SRC", "PYUL_PATCHED")):
    raise SystemExit("Set PYUL_SRC and PYUL_PATCHED to the PyUltraLight source and patched module directories.")
SRC = Path(os.environ["PYUL_SRC"]).resolve()
PATCHED = Path(os.environ["PYUL_PATCHED"]).resolve()
problem = sys.argv[1]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
tmp_root = C.RUNDIR / f"pyul_{problem}_{os.getpid()}"
tmp_root.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PATCHED))
os.chdir(SRC)
for _n in ("IPython", "IPython.core", "IPython.core.display"):      # PyUL imports clear_output from a path newer IPython removed; unused here
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["IPython.core.display"].clear_output = lambda *a, **k: None
import PyUltraLight_win as PyUL  # noqa: E402

PyUL.numba = types.SimpleNamespace(jit=lambda f: f)
CURRENT = {}


def inject_psi0(funct, xarray, yarray, zarray, position, alpha, f, delta_x):
    funct[...] = CURRENT["psi0_code"]
    return funct


PyUL.initsoliton = inject_psi0


def run_one(N, steps):
    meta, psi0 = C.load_ic_meta(problem, N)
    T, hbt, G = float(meta["T"]), float(meta["hbt"]), float(meta["G"])
    CURRENT["psi0_code"] = psi0 * np.sqrt(G) / hbt
    dx = C.L / N
    T_code = T * hbt
    min_int = int(T_code / (dx ** 2 / np.pi) + 1)
    want = steps - 1                                    # with save_number = 1 PyUL adds one step: actual = want + 1
    step_factor = min_int / (want + 0.5)
    m2 = int(min_int / step_factor)
    assert m2 == want and 1 < m2, (m2, want)           # PyUL's own rounding reproduces `steps` exactly
    run_dir = tmp_root / f"N{N}_s{steps}"
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):     # PyUL prints a progress bar per step
      PyUL.evolve(central_mass=0.0, num_threads=threads, length=C.L, length_units='', resol=N, duration=T_code, duration_units='',
                step_factor=step_factor, save_number=1, save_options=[False, True, False, False, False],
                save_path=os.path.relpath(run_dir, SRC).replace(os.sep, '/'), npz=False, npy=True, hdf5=False,
                s_mass_unit='', s_position_unit='', s_velocity_unit='', solitons=[[1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0]],
                start_time=0.0)
    wall = time.time() - t0
    sub = Path(run_dir / (run_dir / "timestamp.txt").read_text().strip())
    files = sorted(sub.glob("psi_#*.npy"), key=lambda p: int(p.stem.split("#")[1]))
    psi = np.load(files[-1]) * hbt / np.sqrt(G)          # back to our units
    shutil.rmtree(run_dir)
    return np.asarray(psi, dtype=np.complex128), T / steps, wall


if __name__ == "__main__":
    for N, steps, order, mode in C.jobs(problem, "pyul"):
        out = C.OUTDIR / (C.run_name("pyul", problem, N, steps, order, mode) + ".npz")
        if out.exists():
            continue
        psi, h, wall = run_one(N, steps)
        np.savez(out, psi=psi, h=h, steps=steps, order=2, N=N, wall=wall)
        print(f"pyul {problem} N={N} steps={steps}: wall {wall:.1f} s ({wall / steps * 1e3:.1f} ms/step)", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

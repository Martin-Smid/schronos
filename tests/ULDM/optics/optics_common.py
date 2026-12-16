"""Common code for the optics tests of the Schroedinger solver (paraxial optics = Schroedinger equation with z as time).

MAPPING (written once here; every test_optics_*.py refers to it)
  paraxial wave equation (scalar envelope A(x_perp, z), carrier exp(i k z), refractive index n = n0 + dn(x_perp)):
        i dA/dz = -(1/(2k)) Laplacian_perp A  -  k (dn/n0) A
  Schroedinger equation of the solver with use_units=False (hbar = m = 1):
        i dpsi/dt = -(1/2) Laplacian psi + V psi
  Rescale the transverse coordinate x' = sqrt(k) x (z' = z): then -(1/(2k)) d2/dx2 = -(1/2) d2/dx'2, i.e. the solver always works
  with k = 1 (all lengths below are "k = 1 lengths", wavelength lambda = 2 pi k^-1 = 2 pi, hbar~ = 1/k = 1). Then
        z <-> t,   A <-> psi,   V(x) = -k dn/n0 (a potential well = a region of higher index),   |A|^2 <-> |psi|^2 (intensity).
  Dimensions: a 1D solver run = a planar slab waveguide / slit geometry (ONE transverse dimension, the field does not depend on
  y); a 2D run = a beam with TWO transverse dimensions (x, y). The transverse box is periodic: it is chosen so large that the
  field vanishes at its edge, except for the Talbot test (periodicity is the physics there).
  Kerr medium: dn = n2 I  ->  V = g |psi|^2 with g = -k n2 / n0 (g < 0 is self-focusing).
  Conventions of the solver: psi ~ exp(i q x - i q^2 t / 2), so the paraxial plane wave exp(i q x) acquires the phase -q^2 z/(2k);
  a diverging wave front is exp(+i k x^2 / (2 R)) and a converging lens (focal length f) is the factor exp(-i k x^2 / (2 f)).

Not an optics-only module: nothing here changes solver physics, units or defaults. The solver is run through Simulation_Class
exactly as in tests/ULDM/lho_analytic/lho_common.py (use_units=False, use_gravity=False, static_potential callable, own initial
psi written into wave_vector[0].psi, strict_time_step = False because the split-step scheme is unitary and the dispersion
"limit" of check_time_step_restriction is only advice).

Interior snapshots of order 2 hold the state before the closing half kick (docs/evolution_class/integration.md); they are
synchronised here with exp(-i h V / 2) (V = static + sponge potential), see run_solver. Order 4 snapshots are synchronous.
"""
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import io
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import cupy as cp  # noqa: E402

warnings.simplefilter("ignore")
RESULTS = ROOT / "tests" / "ULDM" / "results" / "optics"


def axes_of(sim):
    """1D coordinate vectors (numpy) of the solver grid."""
    d = sim.dim
    out = []
    for i in range(d):
        g = cp.asnumpy(sim.grids[i])
        out.append(g[tuple(slice(None) if j == i else 0 for j in range(d))])
    return out


def mesh(axes):
    """numpy meshgrid (indexing 'ij') of the axes, the same layout as the solver arrays."""
    return np.meshgrid(*axes, indexing="ij") if len(axes) > 1 else [axes[0]]


def grid_axes(N, L, dim):
    """The axes the solver will use: x_j = -L/2 + j L/N, j = 0..N-1 (periodic box, no endpoint)."""
    x = -L / 2 + (L / N) * np.arange(N)
    return [x] * dim


def run_solver(dim, N, L, psi0_func, h, steps_per_snap, n_snap, V_func=None, order=4, use_sponge=False, sponge_V0=0.6, sim_kwargs=None):
    """Run the solver (hbar = m = 1, no gravity) and return (z, psi) with z = 0, s h, 2 s h ... (s = steps_per_snap) and psi of
    shape (n_snap + 1,) + (N,) * dim (numpy complex128), all snapshots synchronised.

    psi0_func(axes) -> complex array (N,)*dim, the initial field (NOT normalised: the solver keeps the amplitude).
    V_func(grids) -> real or complex array (N,)*dim, the static potential (V = -k dn/n0; an imaginary part absorbs).
    sim_kwargs: extra Simulation_Class arguments (the Kerr tests pass self_int_model='kerr', self_int_g=g; use order 4 then: the
    nonlinear kick is not undone for order-2 interior snapshots here).
    The wall time is stored in run_solver.last_wall."""
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_vector_class import Wave_vector_class

    steps = steps_per_snap * n_snap
    root = tempfile.mkdtemp(prefix="optics_run_")
    t_wall = time.time()
    potential = None
    if V_func is not None:
        def potential(sim):
            return cp.asarray(V_func(mesh(axes_of(sim))))
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            sim = Simulation_Class(dim=dim, boundaries=[(-L / 2, L / 2)] * dim, N=N, total_time=steps * h, h=h, order_of_evolution=order,
                                   use_gravity=False, use_units=False, static_potential=potential, use_sponge=use_sponge,
                                   sponge_V0=sponge_V0, output_root=root, **(sim_kwargs or {}))
            sim.strict_time_step = False
            wv = Wave_vector_class(simulation=sim, packet_type="LHO", means=[0.0] * dim, st_deviations=[1.0] * dim,
                                   momenta=[0] * dim, spin=0, polarization_coefficients=[1.0], polarization_phases=[0.0])
            axes = axes_of(sim)
            wv.wave_vector[0].psi = np.asarray(psi0_func(axes), dtype=np.complex128)
            sim.add_wave_vector(wv)
            sim.evolve(save_every=steps_per_snap, diagnostics_every=max(1, steps))
            times = np.array(sim.accessible_times, dtype=float)
            paths = list(sim.wave_values[0])
            vtot = np.zeros((N,) * dim, dtype=np.complex128)
            if V_func is not None:
                vtot = vtot + np.asarray(V_func(mesh(axes)), dtype=np.complex128)
            if use_sponge:
                vtot = vtot + cp.asnumpy(sim.sponge_potential).astype(np.complex128)
        assert len(times) == len(paths) == n_snap + 1, (len(times), len(paths), n_snap)
        psi = np.array([np.load(p) for p in paths])
        if order == 2:
            psi[1:-1] *= np.exp(-0.5j * h * vtot)          # closing half kick of the fused interior steps
        run_solver.last_wall = time.time() - t_wall
        run_solver.last_times = times
        return times, psi
    finally:
        shutil.rmtree(root, ignore_errors=True)


run_solver.last_wall = 0.0


# ----------------------------------------------------------------------------------------------------------------------
# small helpers used by several tests (all independent of the solver)
# ----------------------------------------------------------------------------------------------------------------------
def l2_rel(a, b, dV):
    """Relative L2 distance ||a - b|| / ||b|| on the grid."""
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2)))


def second_moment_width(I, axes, axis=0):
    """Beam width w = 2 sqrt(<x^2>) of the intensity I along `axis` (for a Gaussian |A|^2 ~ exp(-2 x^2 / w^2): <x^2> = w^2 / 4)."""
    dim = I.ndim
    x = axes[axis].reshape([-1 if j == axis else 1 for j in range(dim)])
    m = I.sum()
    c = (I * x).sum() / m
    return 2.0 * np.sqrt((I * x ** 2).sum() / m - c ** 2)


def save_fig(fig, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def style():
    """Clean matplotlib style: no grid, analytic solid, numeric dashed / markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.grid": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.6, "legend.frameon": False})
    return plt


ANALYTIC = dict(color="#1f3b73", ls="-")
NUMERIC = dict(color="#d1495b", ls="--")

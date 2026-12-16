"""Test: linear quantum-Jeans dispersion of fuzzy dark matter in a periodic box with gravity on.
Linearised Madelung equations for a uniform background rho0 give, for a density perturbation delta ~ cos(k x):
    delta'' = -omega^2 delta,   omega^2 = (hbar_tilde k^2 / 2)^2 - 4 pi G rho0      (hbar_tilde = hbar / m)
(k > k_J: oscillation, k < k_J: growth with gamma = sqrt(-omega^2), k_J^4 = 16 pi G rho0 / hbar_tilde^2).
Setup: psi = sqrt(rho0) (1 + eps cos(k x)) (real, i.e. zero initial velocity, so delta(t) = delta(0) cos(omega t) resp. cosh(gamma t)),
real Simulation_Class.evolve loop with use_gravity=True. The periodic Poisson solver removes the mean density (Jeans swindle, zero mode of the
potential set to 0), which is what the analytic relation assumes. delta(t) is the cos(k x) projection of the density after every step.
rho0 is chosen so that k_J = 2.2 k_1: k = 3 k_1 is stable, k = k_1 unstable. The analytic side uses sim.G and sim.h_bar_tilde (the unit
conversion itself is checked against SI in test_sink_uldm_hui_vs_analytic.py)."""

from pathlib import Path
import sys
import io
import contextlib
import shutil
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from schronos.Classes.Evolution_Class import Evolution_Class
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function

L = 16.0                  # box size [kpc]
EPS = 1.0e-3              # psi amplitude perturbation (density amplitude 2 eps, linear regime)
KJ_OVER_K1 = 2.2
NSTEPS = 400
TOL = 3.0e-2              # relative error of the fitted omega / gamma


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def run_case(N, mode):
    """Evolve with the perturbation on Fourier mode `mode` (k = mode * 2 pi / L); returns (t, delta(t), sim, rho0)."""
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=1.0, h=1.0, order_of_evolution=2, use_gravity=True,
                               use_units=True, use_sponge=False, self_int=False)
    hb, G, k1 = sim.h_bar_tilde, sim.G, 2.0 * np.pi / L
    rho0 = (hb * (KJ_OVER_K1 * k1) ** 2) ** 2 / (16.0 * np.pi * G)
    k = mode * k1
    omega2 = (hb * k ** 2 / 2.0) ** 2 - 4.0 * np.pi * G * rho0
    T = 2.0 * np.pi / np.sqrt(omega2) if omega2 > 0 else 3.0 / np.sqrt(-omega2)      # one period resp. growth by cosh(3) ~ 10
    sim.h = T / NSTEPS
    sim.total_time = T
    sim.num_steps = NSTEPS
    sim.strict_time_step = True
    with quiet():
        wf = Wave_function(sim, packet_type="blank", means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    wf.psi = (np.sqrt(rho0) * (1.0 + EPS * cp.cos(k * cp.asarray(sim.grids[0])))).astype(cp.complex128)
    sim.wave_functions.append(wf)
    with quiet():
        sim.initialize_simulation()
    x, samples, original = cp.asarray(sim.grids[0]), [], Evolution_Class.__dict__["_density_max_location"]

    def spy(density):              # called with the total density at t = 0 and after every step
        samples.append(2.0 * float(cp.mean(density * cp.cos(k * x))) / rho0)
        return original.__func__(density)

    Evolution_Class._density_max_location = staticmethod(spy)
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    finally:
        Evolution_Class._density_max_location = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    samples = np.array(samples[:NSTEPS + 1])
    return np.arange(len(samples)) * sim.h, samples, sim, omega2


def fit(t, d, shape, bounds):
    """Least-squares fit of d(t) = d(0) shape(w t) over w (shape = cos or cosh)."""
    res = minimize_scalar(lambda w: np.sum((d - d[0] * shape(w * t)) ** 2), bounds=bounds, method="bounded", options=dict(xatol=1e-10))
    return res.x, np.max(np.abs(d - d[0] * shape(res.x * t))) / np.max(np.abs(d))


def save_evidence(N, cases):
    """Save delta(t) vs the analytic curve (+ residual) for both k as PNG and CSV into tests/ULDM/results/ (evidence only, nothing asserted)."""
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex="col", gridspec_kw=dict(height_ratios=[3, 1]))
    cols = {}
    for j, (label, t, d, shape, w_fit, w_an) in enumerate(cases):
        ana = d[0] * shape(w_an * t)
        ax[0, j].plot(t, d, "o", ms=3, label="simulation")
        ax[0, j].plot(t, ana, "-", label=f"analytic ({shape.__name__}, w = {w_an:.4f} 1/Gyr)")
        ax[0, j].plot(t, d[0] * shape(w_fit * t), "--", label=f"fit (w = {w_fit:.4f} 1/Gyr)")
        ax[0, j].set_title(f"N={N}, {label}")
        ax[0, j].set_ylabel("delta(t) = cos(kx) density amplitude / rho_0")
        ax[0, j].legend()
        ax[1, j].plot(t, (d - ana) / np.max(np.abs(d)), "k-")
        ax[1, j].set_xlabel("t [Gyr]")
        ax[1, j].set_ylabel("(sim - analytic) / max|sim|")
        cols[f"t_{j}"], cols[f"delta_sim_{j}"], cols[f"delta_analytic_{j}"] = t, d, ana
    fig.tight_layout()
    fig.savefig(out / f"jeans_N{N}.png", dpi=120)
    plt.close(fig)
    np.savetxt(out / f"jeans_N{N}.csv", np.column_stack(list(cols.values())), delimiter=",", header=",".join(cols), comments="")


def main():
    for N in (16, 32):
        cases = []
        t0 = time.time()
        t, d, sim, w2 = run_case(N, 3)                                                  # stable
        w_an = np.sqrt(w2)
        w_fit, resid = fit(t, d, np.cos, (0.5 * w_an, 1.5 * w_an))
        cases.append(("stable, k = 3 k_1", t, d, np.cos, w_fit, w_an))
        print(f"N={N} stable   (k = 3 k_1): omega fit {w_fit:.5f}, analytic {w_an:.5f} 1/Gyr, ratio {w_fit / w_an:.5f}, max residual {resid:.2e}")
        assert abs(w_fit / w_an - 1.0) < TOL, f"N={N}: oscillation frequency off, ratio {w_fit / w_an:.4f}"
        assert resid < 3.0e-2, f"N={N}: delta(t) is not a cosine, residual {resid:.2e}"

        t, d, sim, w2 = run_case(N, 1)                                                  # unstable
        g_an = np.sqrt(-w2)
        g_fit, resid = fit(t, d, np.cosh, (0.5 * g_an, 1.5 * g_an))
        cases.append(("unstable, k = k_1", t, d, np.cosh, g_fit, g_an))
        save_evidence(N, cases)
        print(f"N={N} unstable (k = k_1):   gamma fit {g_fit:.5f}, analytic {g_an:.5f} 1/Gyr, ratio {g_fit / g_an:.5f}, max residual {resid:.2e}, "
              f"growth {d[-1] / d[0]:.2f} ({time.time() - t0:.0f} s for both)")
        assert abs(g_fit / g_an - 1.0) < TOL, f"N={N}: growth rate off, ratio {g_fit / g_an:.4f}"
        assert resid < 3.0e-2, f"N={N}: delta(t) is not a cosh, residual {resid:.2e}"
    print("PASS: linear quantum-Jeans oscillation and growth rates agree with omega^2 = (hbar k^2/2m)^2 - 4 pi G rho0")
    print("PASS")
    return True


if __name__ == "__main__":
    main()

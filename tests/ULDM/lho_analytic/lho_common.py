"""Common code for the comparison of the Schroedinger solver with the exact linear harmonic oscillator (1D, 2D, 3D).

Setting: use_units=False (h_bar_tilde = 1, i.e. hbar = m = 1), use_gravity=False, V = sum_i omega_i^2 x_i^2 / 2 given as
static_potential, periodic box (-L/2, L/2)^d. All exact solutions are written here from the textbook formulas, independently of
schronos/Functions/Schrodinger_eq_functions.py (that module is compared separately in lho_helper_check.py).

Exact solutions (hbar = m = 1):
  * eigenstate  psi_n(x, t) = prod_i  (w_i / pi)^(1/4) (2^n_i n_i!)^(-1/2) H_n_i(sqrt(w_i) x_i) exp(-w_i x_i^2 / 2) * exp(-i E t),
                E = sum_i w_i (n_i + 1/2);
  * Gaussian    psi(x, 0) = prod_i (pi s_i^2)^(-1/4) exp(-(x_i - x0_i)^2 / (2 s_i^2))   (coherent state if s_i^2 = 1 / w_i).
    The Gaussian ansatz psi = exp(-a x^2 + b x + c) in 1D gives the ODEs  a' = i (w^2/2 - 2 a^2),  b' = -2 i a b,  c' = -i (a - b^2/2);
    they are integrated to 1e-13 (DOP853) and give psi(x, t) of every Gaussian (coherent, squeezed, displaced + squeezed).
    Closed forms used for the centre and the width (checked against the ODE in selftest()):
        <x>(t)   = x0 cos(w t)       (zero initial momentum),
        var(t)   = (s^2 / 2) cos^2(w t) + sin^2(w t) / (2 s^2 w^2).
"""
from contextlib import redirect_stderr, redirect_stdout
from math import factorial
import io
import shutil
import tempfile
import time
import warnings

import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.integrate import solve_ivp, trapezoid

import cupy as cp

warnings.simplefilter("ignore")


# ----------------------------------------------------------------------------------------------------------------------
# exact solutions
# ----------------------------------------------------------------------------------------------------------------------
def eigen_energy(n, omega):
    return float(sum(w * (k + 0.5) for k, w in zip(n, omega)))


def eigenfunction_1d(x, n, w):
    """Normalised 1D eigenfunction of the oscillator with frequency w (hbar = m = 1), physicists' Hermite polynomial."""
    beta = np.sqrt(w)
    coeff = np.zeros(n + 1)
    coeff[n] = 1.0
    return (beta ** 2 / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n)) * hermval(beta * x, coeff) * np.exp(-0.5 * (beta * x) ** 2)


def gaussian_abc(x0, s, w, times):
    """a(t), b(t), c(t) (complex arrays over `times`) of psi = exp(-a x^2 + b x + c) started from the real Gaussian x0, s."""
    y0 = np.array([1 / (2 * s ** 2), x0 / s ** 2, -0.25 * np.log(np.pi * s ** 2) - x0 ** 2 / (2 * s ** 2)], dtype=complex)

    def rhs(t, y):
        a, b, c = y
        return [1j * (w ** 2 / 2 - 2 * a ** 2), -2j * a * b, -1j * (a - b ** 2 / 2)]

    times = np.asarray(times, dtype=float)
    sol = solve_ivp(rhs, (0, times.max() if times.max() > 0 else 1.0), y0, method="DOP853", t_eval=times, rtol=1e-13, atol=1e-15)
    assert sol.success and sol.y.shape[1] == len(times)
    return sol.y


def gaussian_centre(x0, w, t):
    return x0 * np.cos(w * t)


def gaussian_var(s, w, t):
    return 0.5 * s ** 2 * np.cos(w * t) ** 2 + np.sin(w * t) ** 2 / (2 * s ** 2 * w ** 2)


def gaussian_energy(x0, s, w):
    """Energy per unit mass of the Gaussian: sum of 1/2 <p^2> + 1/2 w^2 <x^2>, per dimension."""
    a0 = 1 / (2 * s ** 2)
    return 0.5 * a0 + 0.5 * w ** 2 * (x0 ** 2 + 1 / (4 * a0))


class Case:
    """One exact solution. kind: 'eigen' (n tuple) or 'gauss' (x0, s tuples); omega is a tuple (one frequency per dimension)."""

    def __init__(self, name, dim, kind, omega, n=None, x0=None, s=None):
        self.name, self.dim, self.kind = name, dim, kind
        self.omega = tuple(float(w) for w in omega[:dim])
        self.n = tuple(n[:dim]) if n is not None else None
        self.x0 = tuple(float(v) for v in x0[:dim]) if x0 is not None else (0.0,) * dim
        self.s = tuple(float(v) for v in s[:dim]) if s is not None else tuple(1 / np.sqrt(w) for w in self.omega)

    @property
    def energy(self):
        if self.kind == "eigen":
            return eigen_energy(self.n, self.omega)
        return float(sum(gaussian_energy(x0, s, w) for x0, s, w in zip(self.x0, self.s, self.omega)))

    def factors(self, axes, times):
        """List over dimensions of arrays (len(times), N): exact 1D factors (the common phase of eigenstates is in factor 0)."""
        times = np.asarray(times, dtype=float)
        out = []
        for i, x in enumerate(axes):
            if self.kind == "eigen":
                f = np.tile(eigenfunction_1d(x, self.n[i], self.omega[i]).astype(complex), (len(times), 1))
                if i == 0:
                    f = f * np.exp(-1j * self.energy * times)[:, None]
            else:
                a, b, c = gaussian_abc(self.x0[i], self.s[i], self.omega[i], times)
                f = np.exp(-a[:, None] * x[None, :] ** 2 + b[:, None] * x[None, :] + c[:, None])
            out.append(f)
        return out

    def exact_moments(self, t):
        """Exact <x_i>, var_i for eigenstates (0, 1/(2w)(2n+1)) and Gaussians (closed forms)."""
        if self.kind == "eigen":
            return (np.zeros(self.dim), np.array([(2 * k + 1) / (2 * w) for k, w in zip(self.n, self.omega)]))
        return (np.array([gaussian_centre(x0, w, t) for x0, w in zip(self.x0, self.omega)]),
                np.array([gaussian_var(s, w, t) for s, w in zip(self.s, self.omega)]))


def outer(factors):
    """Product of 1D factors (cupy arrays) onto the d-dimensional grid."""
    d = len(factors)
    psi = None
    for i, f in enumerate(factors):
        shape = [1] * d
        shape[i] = f.shape[0]
        term = f.reshape(shape)
        psi = term if psi is None else psi * term
    return psi


# ----------------------------------------------------------------------------------------------------------------------
# running the solver
# ----------------------------------------------------------------------------------------------------------------------
def axes_of(sim):
    """1D coordinate vectors of the simulation grid (numpy)."""
    d = sim.dim
    out = []
    for i in range(d):
        g = cp.asnumpy(sim.grids[i])
        idx = tuple(slice(None) if j == i else 0 for j in range(d))
        out.append(g[idx])
    return out


def run_case(case, N, L, order, h, total_time, n_snap, inject=False, strict=False):
    """Run the solver for one case and compare it with the exact solution at n_snap + 1 snapshot times (t = 0 included).

    Returns a dict of numpy arrays over snapshots: t, err (L2 error of psi, relative to |psi_exact| = 1), mass, centre (S, d),
    var (S, d), energy, plus h_limit_advised (the stability advice of Simulation_Class) and wall time.
    inject=True overwrites the initial state of the LHO packet by our own exact psi(0) (needed for excited states; the
    ground state, coherent and squeezed states use the code's own 'LHO' packet, whose st_deviations = s and means = x0)."""
    from schronos.Classes.Simulation_Class import Simulation_Class
    from schronos.Classes.Wave_vector_class import Wave_vector_class

    d = case.dim
    omega = cp.asarray(case.omega)
    steps = int(round(total_time / h))
    assert abs(steps * h - total_time) < 1e-9 * total_time, "total_time must be a multiple of h"
    save_every = max(1, steps // n_snap)
    root = tempfile.mkdtemp(prefix="lho_run_")
    t_wall = time.time()

    def potential(sim):
        return 0.5 * sum(float(w) ** 2 * g ** 2 for w, g in zip(case.omega, sim.grids))

    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            sim = Simulation_Class(dim=d, boundaries=[(-L / 2, L / 2)] * d, N=N, total_time=steps * h, h=h, order_of_evolution=order,
                                   use_gravity=False, use_units=False, static_potential=potential, output_root=root)
            sim.strict_time_step = strict
            wv = Wave_vector_class(simulation=sim, packet_type="LHO", means=list(case.x0), st_deviations=list(case.s),
                                   momenta=[0] * d, spin=0, polarization_coefficients=[1.0], polarization_phases=[0.0])
            axes = axes_of(sim)
            dV = float(np.prod(sim.dx))
            if inject or case.kind == "eigen":
                psi0 = cp.asnumpy(outer([cp.asarray(f[0]) for f in case.factors(axes, [0.0])]))
                psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0) ** 2) * dV)
                wv.wave_vector[0].psi = psi0.astype(np.complex128)
            sim.add_wave_vector(wv)
            sim.evolve(save_every=save_every, diagnostics_every=max(1, steps))
        times = np.array(sim.accessible_times, dtype=float)
        paths = list(sim.wave_values[0])
        assert len(times) == len(paths)
        res = analyse(case, sim, axes, dV, times, paths, h, order)
        res["wall"] = time.time() - t_wall
        res["steps"] = steps
        res["h"] = h
        res["N"], res["L"], res["order"] = N, L, order
        res["h_advised"] = h_advised(sim, case)
        return res
    finally:
        shutil.rmtree(root, ignore_errors=True)


def h_advised(sim, case):
    """The limit of Simulation_Class.check_time_step_restriction (0.5 * min(dispersion, potential) constraint)."""
    dx = min(sim.dx)
    first = 4 / (3 * np.pi) * dx ** 2
    vmax = float(cp.abs(sim.static_potential(sim)).max())
    second = 2 * np.pi / max(vmax, 1e-10)
    return 0.5 * min(first, second)


def analyse(case, sim, axes, dV, times, paths, h, order):
    """Compare every snapshot with the exact solution. Interior snapshots hold the state after the drift with the closing half kick
    still pending (docs/evolution_class/integration.md); they are synchronised here by psi -> exp(-i h V / 2) psi before the
    comparison (err_raw is the error without it; |psi|^2 is the same in both). Only order 2 fuses the interior kicks;
    the order-4 step is a closed composition (starts and ends with the kick v2), so its snapshots are not corrected."""
    d = case.dim
    N = len(axes[0])
    L = float(axes[0][-1] - axes[0][0]) * N / (N - 1)
    dx = sim.dx[0]
    xs = [cp.asarray(a) for a in axes]
    k = [cp.asarray(2 * np.pi * np.fft.fftfreq(N, d=dx))] * d
    ksq = None
    for i, ki in enumerate(k):
        shape = [1] * d
        shape[i] = N
        term = (ki ** 2).reshape(shape)
        ksq = term if ksq is None else ksq + term
    vpot = sum(0.5 * w ** 2 * x.reshape([N if j == i else 1 for j in range(d)]) ** 2
               for i, (w, x) in enumerate(zip(case.omega, xs)))
    facs_all = case.factors(axes, times)
    keys = ("err", "err_raw", "mass", "energy")
    out = {key: np.zeros(len(times)) for key in keys}
    out["centre"] = np.zeros((len(times), d))
    out["var"] = np.zeros((len(times), d))
    out["centre_exact"] = np.zeros((len(times), d))
    out["var_exact"] = np.zeros((len(times), d))
    for j, (t, p) in enumerate(zip(times, paths)):
        psi = cp.asarray(np.load(p))
        exact = outer([cp.asarray(f[j]) for f in facs_all])
        out["err_raw"][j] = float(cp.sqrt(cp.sum(cp.abs(psi - exact) ** 2) * dV))
        if order == 2 and 0 < j < len(times) - 1:
            psi = psi * cp.exp(-0.5j * h * vpot)
        out["err"][j] = float(cp.sqrt(cp.sum(cp.abs(psi - exact) ** 2) * dV))
        rho = cp.abs(psi) ** 2
        mass = float(cp.sum(rho) * dV)
        out["mass"][j] = mass
        for i in range(d):
            shape = [N if q == i else 1 for q in range(d)]
            xi = xs[i].reshape(shape)
            c = float(cp.sum(rho * xi) * dV / mass)
            out["centre"][j, i] = c
            out["var"][j, i] = float(cp.sum(rho * xi ** 2) * dV / mass) - c ** 2
        ce, ve = case.exact_moments(t)
        out["centre_exact"][j], out["var_exact"][j] = ce, ve
        psik = cp.fft.fftn(psi)
        kin = 0.5 * float(cp.sum(ksq * cp.abs(psik) ** 2)) / psi.size * dV
        pot = float(cp.sum(vpot * rho) * dV)
        out["energy"][j] = (kin + pot) / mass
    out["t"] = times
    return out


def summarise(res, case):
    """Scalars from a result dict: max over snapshots of the L2 error, centre / width errors, energy error and drift."""
    sd_exact = np.sqrt(res["var_exact"])
    sd = np.sqrt(res["var"])
    return {
        "err_max": float(res["err"].max()),
        "err_end": float(res["err"][-1]),
        "err_raw_max": float(res["err_raw"].max()),
        "centre_err": float(np.abs(res["centre"] - res["centre_exact"]).max()),
        "width_err": float(np.abs(sd - sd_exact).max()),
        "mass_dev": float(np.abs(res["mass"] - 1).max()),
        "E_exact": case.energy,
        "E_err": float(np.abs(res["energy"] - case.energy).max()),
        "E_drift": float(np.abs(res["energy"] - res["energy"][0]).max()),
    }


def selftest():
    """Closed forms of the Gaussian moments against the ODE solution (independent derivations); eigenfunction norm."""
    x = np.linspace(-12, 12, 4001)
    t = np.linspace(0, 13, 14)
    for x0, s, w in ((1.7, 0.6, 1.0), (0.0, 1.4, 1.3), (-2.0, 1 / np.sqrt(0.8), 0.8)):
        a, b, c = gaussian_abc(x0, s, w, t)
        for j, tj in enumerate(t):
            rho = np.abs(np.exp(-a[j] * x ** 2 + b[j] * x + c[j])) ** 2
            m = trapezoid(rho, x)
            mean = trapezoid(rho * x, x) / m
            var = trapezoid(rho * x ** 2, x) / m - mean ** 2
            assert abs(m - 1) < 1e-10 and abs(mean - gaussian_centre(x0, w, tj)) < 1e-9 and abs(var - gaussian_var(s, w, tj)) < 1e-9
    for n in range(5):
        assert abs(trapezoid(eigenfunction_1d(x, n, 1.3) ** 2, x) - 1) < 1e-12
    print("selftest OK: ODE Gaussian == closed forms for centre and width, eigenfunctions normalised")


# standard cases (frequencies are non-isotropic where the name says so)
OMEGA_ANISO = (1.0, 1.3, 0.8)


def standard_cases(dim):
    iso = (1.0, 1.0, 1.0)
    return [
        Case("ground", dim, "eigen", iso, n=(0, 0, 0)),
        Case("excited", dim, "eigen", iso, n=(1, 0, 0)),
        Case("excited_aniso", dim, "eigen", OMEGA_ANISO, n=(2, 1, 1)),
        Case("coherent", dim, "gauss", iso, x0=(2.0, 1.5, 1.0)),
        Case("coherent_aniso", dim, "gauss", OMEGA_ANISO, x0=(2.0, 1.5, 1.0)),
        Case("squeezed", dim, "gauss", iso, s=(0.6, 0.8, 1.3), x0=(0.0, 0.0, 0.0)),
        Case("displaced_squeezed", dim, "gauss", OMEGA_ANISO, s=(0.6, 0.8, 1.3), x0=(1.5, -1.0, 0.8)),
    ]


if __name__ == "__main__":
    selftest()

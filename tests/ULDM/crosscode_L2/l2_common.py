"""Shared definitions of the cross-code L2 benchmark (ours / jaxion / PyUltraLight): problems, job lists, file names, metrics.

Pure Schroedinger-Poisson, periodic box L = 20 kpc, m = 2.5e-22 eV, units kpc / Msun / Gyr, hbar_tilde = hbar/m and G of OUR code
(jaxion's constants are overridden to the same values, PyUltraLight is rescaled to its hbar = m = G = 1 units).
psi is sqrt(density) [sqrt(Msun/kpc^3)] on an N^3 grid, x_j = -L/2 + j dx (index grid; the other codes' grid offsets do not matter
for a translation-invariant periodic problem).

Problems
  gauss    : free Gaussian packet (sigma = 0.5 kpc, plane-wave boost k = 2 pi 3 / L along x) with a negligible mass 1e-8 Msun, so that
             self-gravity is ~1e-14 and the exact free solution (periodic sum of Gaussians) is the reference. PyUL cannot switch gravity off.
  soliton  : ground state (M = 5.309e7 Msun) at rest: stationary, psi(t) = exp(-i w t) psi0. Reference: ours order 4 at 4x more steps.
  merger   : two equal solitons at fixed +-2.0702 kpc, approach speed v_vir/2 each. Reference: ours order 4 at 4x more steps (N = 256: 2x).
Job sets (see jobs()):  hscan = N in (64, 128) x 5 step counts (factor 16 in h);  nscan = N in (32, 64, 128, 256) at the smallest h;
ref = ours order 4 with more steps (the reference solutions of the non-analytic problems).
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MERGER_X0 = 2.0702  # kpc, fixed across resolutions
RES = ROOT / "tests/ULDM/results/crosscode_L2_fixed_ic"
ICDIR, RUNDIR, OUTDIR = RES / "ic", RES / "runs", RES / "out"
for _d in (ICDIR, RUNDIR, OUTDIR):
    _d.mkdir(parents=True, exist_ok=True)

L, M_EV, M_SOL = 20.0, 2.5e-22, 53_090_064.0
PROFILE = "schronos/solitons/GroundState(1).dat"
M_GAUSS, S0, KBOOST_N = 1e-8, 0.5, 3          # gauss: mass [Msun], sigma of psi's Gaussian exp(-r^2/(4 s0^2)), boost wave number index

PROBLEMS = {
    "gauss":   dict(T=0.2,  steps=[20, 40, 80, 160, 320], analytic=True),
    "soliton": dict(T=0.75, steps=[75, 150, 300, 600, 1200], analytic=False),
    "merger":  dict(T=1.0,  steps=[100, 200, 400, 800, 1600], analytic=False),
}
HSCAN_N, NSCAN_N = (64, 128), (32, 64, 128, 256)
MAXN = {"ours": 256, "jaxion": 256, "pyul": 128}      # PyUL (CPU) is limited to N <= 128
if os.environ.get("L2_MAXN"):                       # smoke tests on a small GPU: L2_MAXN=128
    MAXN = {k: min(v, int(os.environ["L2_MAXN"])) for k, v in MAXN.items()}


def jobs(problem, code):
    """List of (N, steps, order, mode) jobs of one code for one problem (deduplicated, deterministic order). mode: 'matched' or 'native'."""
    P = PROBLEMS[problem]
    st, orders = P["steps"], ((2, 4) if code == "ours" else (2,))
    out = []
    for N in HSCAN_N:
        out += [(N, s, o, "matched") for s in st for o in orders]
    for N in NSCAN_N:
        out += [(N, st[-1], o, "matched") for o in orders]
    if code == "ours" and not P["analytic"]:
        # For each same-grid reference, refine time and space separately.
        out += [(N, factor * st[-1], 4, "matched") for N in HSCAN_N for factor in (4, 8)]
        out += [(256, factor * st[-1], 4, "matched") for factor in (2, 4)]
    if code == "jaxion" and not P["analytic"]:
        out += [(64, st[-1], 2, "native")]
    seen, res = set(), []
    for j in out:
        if j not in seen and j[0] <= MAXN[code]:
            seen.add(j)
            res.append(j)
    return res


def run_name(code, problem, N, steps, order, mode="matched"):
    return f"{code}_{problem}_N{N}_s{steps}_o{order}" + ("" if mode == "matched" else "_native")


def ic_path(problem, N):
    return ICDIR / f"ic_{problem}_N{N}.npz"


def grid(N):
    return -L / 2 + (L / N) * np.arange(N)


# ---------- exact solution of the free Gaussian (periodic sum of images; separable in x, y, z) ----------
def gauss_amplitude():
    return np.sqrt(M_GAUSS / ((2 * np.pi) ** 1.5 * S0 ** 3))


def gauss_exact(N, t, hbt):
    """psi(x, t) = A f(x,t) f(y,t) f(z,t), f = sum_images (1 + i tau)^(-1/2) exp(-(x - v t)^2 / (4 s0^2 (1 + i tau))) exp(i (k x - hbt k^2 t / 2)),
    tau = hbt t / (2 s0^2), k = 2 pi KBOOST_N / L along x only (so e^{i k L} = 1 and the images add coherently)."""
    x = grid(N)
    k = 2 * np.pi * KBOOST_N / L

    def f(kk):
        tau = hbt * t / (2 * S0 ** 2)
        s = 0
        for n in range(-3, 4):
            xs = x + n * L - hbt * kk * t
            s = s + np.exp(-xs ** 2 / (4 * S0 ** 2 * (1 + 1j * tau))) / np.sqrt(1 + 1j * tau)
        return s * np.exp(1j * (kk * x - 0.5 * hbt * kk ** 2 * t))

    fx, f0 = f(k), f(0.0)
    return gauss_amplitude() * fx[:, None, None] * f0[None, :, None] * f0[None, None, :]


# ---------- numpy diagnostics (same conventions as the earlier cross-code scripts) ----------
def kgrid(N):
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    return np.meshgrid(k, k, k, indexing="ij")


def potential(rho, G):
    N = rho.shape[0]
    kx, ky, kz = kgrid(N)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    pk = -4 * np.pi * G * np.fft.fftn(rho - rho.mean()) / k2
    pk[0, 0, 0] = 0.0
    return np.fft.ifftn(pk).real


def diagnostics(psi, hbt, G):
    N = psi.shape[0]
    dV = (L / N) ** 3
    rho = np.abs(psi) ** 2
    kx, ky, kz = kgrid(N)
    pk = np.fft.fftn(psi)
    K = sum(0.5 * hbt ** 2 * np.sum(np.abs(np.fft.ifftn(1j * k * pk)) ** 2) * dV for k in (kx, ky, kz))
    W = 0.5 * np.sum(rho * potential(rho, G)) * dV
    return dict(mass=rho.sum() * dV, K=K, W=W, E=K + W)


# ---------- metrics ----------
def l2(a, b):
    """Relative L2 norm of the complex difference, ||a - b|| / ||b||."""
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2)))


def l2rho(a, b):
    ra, rb = np.abs(a) ** 2, np.abs(b) ** 2
    return float(np.sqrt(np.sum((ra - rb) ** 2) / np.sum(rb ** 2)))


def l2_phase_free(a, b):
    """L2 after removing the best global phase: min_theta ||a - e^{i theta} b|| / ||b||."""
    ov = np.sum(np.conj(b) * a)
    th = np.angle(ov)
    return l2(a * np.exp(-1j * th), b)


def restrict(psi, N):
    """Subsample a finer grid onto the N grid (the grids nest: x_j = -L/2 + j dx)."""
    s = psi.shape[0] // N
    return psi[::s, ::s, ::s]


def load_ic_meta(problem, N):
    z = np.load(ic_path(problem, N))
    return {k: z[k] for k in z.files if k != "psi0"}, z["psi0"]


def observed_order(h, e):
    """Slopes log(e_i/e_{i+1}) / log(h_i/h_{i+1}) between consecutive points (h descending or ascending) and the least-squares slope."""
    h, e = np.asarray(h, float), np.asarray(e, float)
    o = np.argsort(h)
    h, e = h[o], e[o]
    pair = np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])
    fit = np.polyfit(np.log(h), np.log(e), 1)[0]
    return pair, float(fit)

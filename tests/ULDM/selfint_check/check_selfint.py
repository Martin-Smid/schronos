"""HISTORICAL (2026-12-11): validation that found the removed self-interaction term wrong; it calls Propagator_Class.get_self_int_potential and the
self_int=True / a_s interface, which no longer exist, so it does not run any more. The replacement tests are tests/ULDM/test_selfint_*.py.

Validation of Propagator_Class.get_self_int_potential (READ/TEST only, no solver files are changed).

Source of the term: Jain & Amin, i-SPin, arXiv:2211.08433. Paper (scalar, n = 1, eq. 2.12 dimensionless):
    i d_t psi = -1/2 lap psi + Phi psi - lam [ psi psi psi* + 2 rho psi ]  = ... - 3 lam |psi|^2 psi
Code (units hbar = m = c = 1, use_units=False):  V_code = 8 pi a_s (psi*psi + 2 rho psi), used as  psi -> exp(-i h V_code) psi.

Every test is run for the CODE term and for a reference 'kerr' kick  V = g |psi|^2  (g = 24 pi a_s, i.e. the paper
coefficient -3 lam with lam = -8 pi a_s) with the same split-step harness, so the harness itself is checked.
Run:  venv/Scripts/python.exe tests/ULDM/selfint_check/check_selfint.py
"""
import io
import contextlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cupy as cp
import numpy as np
from astropy import units

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Propagator_Class import Propagator_Class

KPC_CM = (1 * units.kpc).to(units.cm).value


def make(N, L, h, a_code, dim=1, use_units=False, m_s=2.5e-22):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(-L / 2, L / 2)] * dim, N=N, total_time=1.0, h=h, order_of_evolution=2,
                               use_gravity=False, use_units=use_units, use_sponge=False, self_int=True, m_s=m_s,
                               a_s=a_code * KPC_CM)
    sim.strict_time_step = False
    prop = Propagator_Class(sim)
    return sim, prop


def kick(prop, sim, psi, mode, g):
    rho = cp.abs(psi) ** 2
    if mode == "code":
        return psi * prop.compute_total_propagator(rho, psi=psi)
    return psi * cp.exp(-1j * sim.h * g * rho)


def evolve(prop, sim, psi, steps, mode, g, record=None):
    kin = prop.compute_kinetic_propagator(time_factor=0.5)   # exp(-i (h/2) hbar_tilde k^2 / 2): a half drift (time_factor=1 is a full drift)
    out = []
    for n in range(steps):
        psi = cp.fft.ifftn(kin * cp.fft.fftn(psi))
        psi = kick(prop, sim, psi, mode, g)
        psi = cp.fft.ifftn(kin * cp.fft.fftn(psi))
        if record is not None:
            out.append(record(psi))
    return psi, out


def main():
    res = {}
    a_code = 0.5 / (24 * np.pi)                      # g = 24 pi a_s = 0.5 (paper reading: repulsive for a_s > 0)

    # ---- (0) algebra: gauge invariance and unitarity of the code potential, scalar, units hbar=m=1
    sim, prop = make(8, 10.0, 0.01, a_code)
    A = 0.5
    print("(0) potential for psi = A exp(i theta), A = 0.5, code vs paper-scalar V_paper = g |psi|^2, g = 24 pi a_s")
    for th in (0.0, 0.5 * np.pi, np.pi):
        psi = cp.full((8,), A * np.exp(1j * th), dtype=cp.complex128)
        V = complex(prop.get_self_int_potential(cp.abs(psi) ** 2, psi, a_code)[0])
        Vp = 24 * np.pi * a_code * A ** 2
        print(f"   theta={th:5.2f}: V_code = {V.real:+.6f} {V.imag:+.6f}i   |exp(-i h V)| = {abs(np.exp(-1j * 0.01 * V)):.8f}   V_paper = {Vp:+.6f}")

    # ---- (a) homogeneous state: phase rate and modulus
    print("(a) homogeneous psi = A (real), T = 1: measured angular frequency and modulus change")
    for A in (0.5, 1.0, 2.0):
        for mode in ("kerr", "code"):
            sim, prop = make(8, 10.0, 0.01, a_code)
            psi0 = cp.full((8,), A + 0j)
            psi, _ = evolve(prop, sim, psi0, 100, mode, 0.5)
            z = complex(psi[0] / A)
            omega = -np.angle(z) / 1.0
            print(f"   A={A}: {mode:5s} omega = {omega:+.6f}  |psi|/A = {abs(z):.6f}   analytic g A^2 = {24*np.pi*a_code*A**2:+.6f}")

    # ---- (c) Bogoliubov on a homogeneous background, repulsive g = +0.5, A = 1 (n = 1)
    L, N, h, steps = 20.0, 64, 0.01, 4000
    x = cp.asarray(np.linspace(-L / 2, L / 2, N, endpoint=False))
    print("(c) Bogoliubov, A = 1, g = 0.5, k = 2 pi m / L:  omega^2 = (k^2/2)(k^2/2 + 2 g n)")
    for m in (1, 2, 3):
        k = 2 * np.pi * m / L
        om_exact = np.sqrt((k * k / 2) * (k * k / 2 + 2 * 0.5))
        for mode in ("kerr", "code"):
            sim, prop = make(N, L, h, a_code)
            psi0 = (1.0 + 1e-3 * cp.cos(k * x)).astype(cp.complex128)
            amp = lambda p: float(cp.real(cp.fft.fft(cp.abs(p) ** 2)[m]) / N)
            psi, ts = evolve(prop, sim, psi0, steps, mode, 0.5, record=amp)
            ts = np.array(ts)
            t = np.arange(1, steps + 1) * h
            # fit omega by scanning (cos + sin) least squares around the expected value
            best = None
            for om in np.linspace(0.2 * om_exact, 3 * om_exact, 3000):
                M = np.c_[np.cos(om * t), np.sin(om * t), np.ones_like(t)]
                c, r, *_ = np.linalg.lstsq(M, ts, rcond=None)
                rr = np.sum((M @ c - ts) ** 2)
                if best is None or rr < best[0]:
                    best = (rr, om)
            rel = np.sqrt(best[0] / len(t)) / (np.std(ts) + 1e-300)
            nrm = float(cp.sum(cp.abs(psi) ** 2) * (L / N))
            print(f"   m={m}: {mode:5s} omega_fit = {best[1]:.5f}  exact {om_exact:.5f}  rel. fit residual {rel:.2e}  norm {nrm:.5f} (initial {L:.5f})")

    # ---- (b) bright 1D soliton, attractive g = -1: psi = eta sech(eta x) exp(i eta^2 t / 2)
    print("(b) bright soliton, g = -1, eta = 1, T = 10, N = 256, L = 40:  L2 error vs exact, norm, centre density")
    L, N, h = 40.0, 256, 0.005
    xs = np.linspace(-L / 2, L / 2, N, endpoint=False)
    x = cp.asarray(xs)
    a_att = -1.0 / (24 * np.pi)
    for mode in ("kerr", "code"):
        sim, prop = make(N, L, h, a_att)
        psi0 = (1.0 / cp.cosh(x)).astype(cp.complex128)
        T = 10.0
        psi, _ = evolve(prop, sim, psi0, int(T / h), mode, -1.0)
        exact = np.exp(1j * 0.5 * T) / np.cosh(xs)
        err = np.sqrt(np.sum(np.abs(cp.asnumpy(psi) - exact) ** 2) / np.sum(np.abs(exact) ** 2))
        norm = float(cp.sum(cp.abs(psi) ** 2) * L / N)
        print(f"   {mode:5s}: rel. L2 error = {err:.3e}   norm = {norm:.5f} (exact 2.0)   max|psi| = {float(cp.abs(psi).max()):.4f} (exact 1)")

    # ---- (e) units: V_code / V_GPE for real units (m_s = 2.5e-22 eV, kpc, Gyr, Msun), same physical a_s
    print("(e) real units: V_code / [4 pi a_s hbar_tilde^2 rho / m]   (scalar GPE with contact g = 4 pi hbar^2 a/m; 3 rho -> rho for the ratio)")
    for m_s in (2.5e-22, 1e-21):
        sim, prop = make(8, 10.0, 0.01, 1e-3, use_units=True, m_s=m_s)
        a_code_kpc = 1e-3
        rho = 1.0                                    # Msun/kpc^3
        psi = cp.full((8,), np.sqrt(rho) + 0j)
        V = complex(prop.get_self_int_potential(cp.abs(psi) ** 2, psi, a_code_kpc)[0])   # psi^2 + 2 rho psi = 3 rho for psi = sqrt(rho)=1
        mcode = sim.mass_s
        gpe = 4 * np.pi * a_code_kpc * sim.h_bar_tilde ** 2 * rho / mcode
        print(f"   m_s = {m_s:g} eV: V_code = {V.real:.4e}, V_GPE = {gpe:.4e}, ratio/3 = {V.real/3/gpe:.4e}, "
              f"2 m/hbar = {2*mcode/sim.h_bar:.4e} (the ratio is not dimensionless: ratio/(2 m/hbar) = {V.real/3/gpe/(2*mcode/sim.h_bar):.4f})")


if __name__ == "__main__":
    main()

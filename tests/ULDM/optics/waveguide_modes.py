"""Independent analytic modes of the symmetric slab waveguide(s), used by test_optics_waveguide.py and test_optics_coupler.py.

Textbook (Saleh & Teich sec. 7.2; Marcuse, Theory of Dielectric Optical Waveguides): scalar TE modes of V(x) = -V0 for |x| < a, 0 outside
(k = 1, hbar = m = 1: i dA/dz = -A''/2 + V A, A = psi(x) exp(-i E z), -V0 < E < 0, i.e. propagation constant beta = k + |E| ... only E matters):
    kappa = sqrt(-2 E),  q = sqrt(2 (E + V0)),
    even modes: psi = cos(q x) inside, cos(q a) exp(-kappa (|x| - a)) outside,  q sin(q a) = kappa cos(q a)   (q tan(q a) = kappa),
    odd modes:  psi = sin(q x) inside, sign(x) sin(q a) exp(-kappa (|x| - a)) outside,  q cos(q a) = -kappa sin(q a)   (-q cot(q a) = kappa),
    q < q_max = sqrt(2 V0); number of guided modes = ceil(2 a q_max / pi).
Roots by a sign-change scan + scipy.optimize.brentq (never from the solver).
Double well (two identical guides at x = +-c, same V0, a, c > a): the supermodes are found by matching at the interfaces:
from the right, psi_II(s) = cos(q (a - s)) + (kappa / q) sin(q (a - s)) in the right guide (s = x - c, decaying exponential outside),
at the inner interface s = -a: psi_L = cos(2 q a) + (kappa/q) sin(2 q a), psi_L' = q sin(2 q a) - kappa cos(2 q a), and in the gap
psi = cosh(kappa x) (even) or sinh(kappa x) (odd), whose logarithmic derivative at x = c - a is kappa tanh(kappa g), kappa coth(kappa g), g = c - a.
"""
import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 on the clusters
from scipy.optimize import brentq


def _kq(E, V0):
    return np.sqrt(-2.0 * E), np.sqrt(2.0 * (E + V0))


def single_modes(V0, a, ngrid=40000):
    """List of (E, parity) of the guided modes of one well, sorted by E (lowest first)."""
    qmax = np.sqrt(2 * V0)
    q = np.linspace(1e-9, qmax * (1 - 1e-12), ngrid)
    kap = np.sqrt(np.maximum(qmax ** 2 - q ** 2, 0.0))
    res = []
    for par, f in (("even", lambda qq, kk: qq * np.sin(qq * a) - kk * np.cos(qq * a)),
                   ("odd", lambda qq, kk: qq * np.cos(qq * a) + kk * np.sin(qq * a))):
        v = f(q, kap)
        for i in np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]:
            r = brentq(lambda qq: f(qq, np.sqrt(max(qmax ** 2 - qq ** 2, 0.0))), q[i], q[i + 1], xtol=1e-15, rtol=1e-15)
            res.append((-V0 + r ** 2 / 2, par))
    res.sort(key=lambda t: t[0])
    return res


def single_profile(x, E, par, V0, a):
    """Normalised mode profile on the points x (analytic normalisation integral)."""
    kap, q = _kq(E, V0)
    xa = np.abs(x)
    if par == "even":
        psi = np.where(xa < a, np.cos(q * x), np.cos(q * a) * np.exp(-kap * (xa - a)))
        norm2 = a + np.sin(2 * q * a) / (2 * q) + np.cos(q * a) ** 2 / kap
    else:
        psi = np.where(xa < a, np.sin(q * x), np.sign(x) * np.sin(q * a) * np.exp(-kap * (xa - a)))
        norm2 = a - np.sin(2 * q * a) / (2 * q) + np.sin(q * a) ** 2 / kap
    return psi / np.sqrt(norm2)


def double_modes(V0, a, c, ngrid=40000):
    """(E_even, E_odd) of the lowest supermodes of two wells at +-c (c > a)."""
    g = c - a
    out = {}
    for par, logd in (("even", lambda kap: kap * np.tanh(kap * g)), ("odd", lambda kap: kap / np.tanh(kap * g))):
        def f(E):
            kap, q = _kq(E, V0)
            psiL = np.cos(2 * q * a) + kap / q * np.sin(2 * q * a)
            dpsiL = q * np.sin(2 * q * a) - kap * np.cos(2 * q * a)
            return dpsiL - psiL * logd(kap)
        Es = np.linspace(-V0 * (1 - 1e-9), -1e-9, ngrid)
        v = np.array([f(E) for E in Es])
        idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
        # keep only sign changes of a continuous function (no poles: kap > 0, q > 0 -> f is continuous)
        roots = [brentq(f, Es[i], Es[i + 1], xtol=1e-15, rtol=1e-15) for i in idx]
        out[par] = sorted(roots)
    return out


def double_profile(x, E, par, V0, a, c, nint=400001, span=None):
    """Supermode profile (even / odd in x) on the points x, normalised by dense quadrature of the analytic expression."""
    kap, q = _kq(E, V0)
    g = c - a

    def raw(xx):
        xa = np.abs(xx)
        s = xa - c
        inner = np.where(par == "even", np.cosh(kap * xa), np.sinh(kap * xa))
        # the gap piece has the value ref at x = c - a; the guide piece and the outside exponential are matched to it
        ref = np.cosh(kap * g) if par == "even" else np.sinh(kap * g)
        # right guide: psi = P cos(q s) + Q sin(q s), s = x - c, matched at s = -a to the gap piece (value ref, slope kap*sinh or kap*cosh)
        val = ref
        der = kap * (np.sinh(kap * g) if par == "even" else np.cosh(kap * g))
        P = val * np.cos(q * a) + der / q * np.sin(q * a)     # solve P cos(qa) - Q sin(qa) = val, P q sin(qa) + Q q cos(qa) = der
        Q = -val * np.sin(q * a) + der / q * np.cos(q * a)
        gval = P * np.cos(q * s) + Q * np.sin(q * s)
        out_val = P * np.cos(q * a) + Q * np.sin(q * a)
        outside = out_val * np.exp(-kap * (xa - c - a))
        y = np.where(xa < g, inner, np.where(xa < c + a, gval, outside))
        return np.where(xx < 0, 1 if par == "even" else -1, 1) * y

    xx = np.linspace(-(c + a + 14 / kap), c + a + 14 / kap, nint)
    norm = np.sqrt(_trapezoid(raw(xx) ** 2, xx))
    return raw(x) / norm

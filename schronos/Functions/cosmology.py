"""Flat matter + Lambda background. All clocks in Gyr."""
import numpy as np
from scipy.interpolate import CubicSpline

from schronos.Errors.Errors import UnsupportedCombinationError


class Cosmology:
    """H0 in Gyr^-1. Public scale-factor range [1e-6, 2]."""

    def __init__(self, Omega_m=0.3, Omega_L=None, H0=0.07158985):
        self.Omega_m = float(Omega_m)
        self.Omega_L = 1 - Omega_m if Omega_L is None else float(Omega_L)
        self.H0 = float(H0)
        if not (0 < Omega_m <= 1 and np.isfinite(H0) and H0 > 0):
            raise ValueError("Require 0 < Omega_m <= 1 and finite positive H0")
        if abs(self.Omega_L + Omega_m - 1) > 1e-14 or not self.Omega_L >= 0:
            raise UnsupportedCombinationError(f"Omega_m={Omega_m}, Omega_L={Omega_L}", "only a flat universe is supported: Omega_m + Omega_L = 1, Omega_L >= 0")

        # Pad both ends. Integrate tau backwards from today to avoid
        # subtracting two large early-time primitives near a=1.
        x = np.arange(-80000, 4001) / 4000
        a = np.exp(x)
        H = self.H(a)
        def primitive(y):
            return CubicSpline(x, y).antiderivative()

        t = primitive(1 / H)(x) + 2 / (3 * H[0])
        tau = -CubicSpline(-x[::-1], (1 / (a*a*H))[::-1]).antiderivative()(-x)
        tau -= tau[80000]
        growth = primitive(a / (a * H / H0)**3)(x) + 0.4 * (a[0] / Omega_m)**2.5
        self._growth = CubicSpline(x, 2.5 * Omega_m * H / H0 * growth)
        self._time = CubicSpline(x, t)
        self._tau = CubicSpline(x, tau)
        self._xt = CubicSpline(t, x, extrapolate=False)
        self._xtau = CubicSpline(tau, x, extrapolate=False)
        self._kick = CubicSpline(tau, a, extrapolate=False).antiderivative()

    @staticmethod
    def _log(a):
        if not np.all((np.asarray(a) >= 1e-6) & (np.asarray(a) <= 2)):
            raise ValueError("Scale factor outside [1e-6, 2]")
        return np.log(a)

    def H(self, a):
        return self.H0 * np.sqrt(self.Omega_m / np.asarray(a, float)**3 + self.Omega_L)

    def t(self, a):
        return self._time(self._log(a))[()]

    def a(self, t):
        return self._inverse(self._xt, t)

    @staticmethod
    def _inverse(spline, value):
        x = spline(value)
        if not np.all(np.isfinite(x)):
            raise ValueError("Time outside the cosmology spline range")
        return np.exp(x)

    def tau(self, a):
        """Integral of da/(a^3 H), zero today."""
        return self._tau(self._log(a))[()]

    def a_tau(self, tau):
        return self._inverse(self._xtau, tau)

    def K(self, tau0, tau1):
        """Signed integral of a d tau."""
        return self._kick(tau1) - self._kick(tau0)

    def D(self, a):
        """Pressureless growing mode, D/a -> 1 at early times."""
        return self._growth(self._log(a))[()]

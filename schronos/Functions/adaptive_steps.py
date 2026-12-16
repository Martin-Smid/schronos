from dataclasses import dataclass
from math import exp, inf, isfinite, nextafter, pi, sqrt
from numbers import Real

from scipy.optimize import brentq


@dataclass(frozen=True)
class AdaptiveSteps:
    """Limits for a periodic order-2 comoving integration in tau (Gyr)."""

    eps_a: float = 0.02
    kinetic_safety: float = 0.5
    phase_safety: float = 0.5
    cfl: float = 0.5
    max_step: float | None = None

    def __post_init__(self):
        for name in ("eps_a", "kinetic_safety", "phase_safety", "cfl", "max_step"):
            value = getattr(self, name)
            if name == "max_step" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
                    or value <= 0 or (name != "max_step" and value > 1)):
                raise ValueError(f"Invalid adaptive limit {name}: {value!r}")

    def next_step(self, bg, tau, tau_end, a_end, dx, *, hbt=None, phi=0., speed=0., acceleration=0.):
        """Return the absolute next tau and the limiting criterion.

        The phase limit uses the initial spatial maximum of the potential
        and the integrated kick weight, not a local approximation to a(tau).
        The particle limit bounds the speed during the drift using the opening
        kick acceleration and an upper bound on a over the candidate interval.
        """
        if not (tau < tau_end and dx > 0) or not all(isfinite(x) and x >= 0 for x in (phi, speed, acceleration)):
            raise ValueError("Invalid clock, grid or field for adaptive cosmology")
        a = float(bg.a_tau(tau))
        a_cap = min(a_end, a * exp(self.eps_a))
        end, limiter = min(
            ((tau_end, "endpoint"), (tau + (self.max_step or inf), "max_step"),
             (float(bg.tau(a_cap)) if a_cap < a_end else tau_end, "expansion")),
            key=lambda limit: limit[0],
        )
        if hbt is not None:
            kinetic = tau + self.kinetic_safety * 4 * dx**2 / (3 * pi * hbt)
            if kinetic < end:
                end, limiter = kinetic, "kinetic"
        if speed or acceleration:
            distance = self.cfl * dx
            # h * (speed + a_cap * acceleration * h / 2) <= distance.
            # The rationalized root also covers zero acceleration.
            cap = 2 * distance / (speed + sqrt(speed**2 + 2 * a_cap * acceleration * distance))
            if tau + cap < end:
                end, limiter = nextafter(tau + cap, tau), "courant"
        if hbt is not None and phi > 0:
            budget = self.phase_safety * 2 * pi * hbt / phi
            if bg.K(tau, end) > budget:
                end = brentq(lambda stop: bg.K(tau, stop) - budget, tau, end, xtol=1e-14)
                limiter = "phase"
        if not tau < end <= tau_end:
            raise FloatingPointError("Adaptive cosmology step cannot advance tau")
        return end, limiter

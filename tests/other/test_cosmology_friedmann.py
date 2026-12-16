"""V0. Independent analytic clocks for matter + Lambda."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import hyp2f1

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Functions.cosmology import Cosmology


def main():
    for kwargs in (dict(Omega_m=0), dict(Omega_m=1.1), dict(H0=0), dict(H0=np.nan)):
        with np.testing.assert_raises(ValueError):
            Cosmology(**kwargs)
    with np.testing.assert_raises(NotImplementedError):
        Cosmology(.3, .6)
    bg = Cosmology()
    for inverse in (bg.a, bg.a_tau):
        for value in (-1e30, 1e30, np.nan):
            with np.testing.assert_raises(ValueError):
                inverse(value)
    a = np.geomspace(.01, .95, 101)
    for m in (1., .3):
        c = Cosmology(m, H0=.07)
        q = (1-m)/m
        B = c.H0*np.sqrt(m)
        t = 2*a**1.5/(3*B) if m == 1 else 2*np.arcsinh(np.sqrt(q*a**3))/(3*B*np.sqrt(q))
        def F(a, p):
            return a**p*hyp2f1(.5, p/3, 1+p/3, -q*a**3)/(p*B)
        tau = F(a, -.5)-F(1., -.5)
        K = F(a, .5)-F(1., .5)
        h = a*1e-5
        lo, hi = c.tau(a-h), c.tau(a+h)
        pairs = [(c.a(t), a), (c.t(a), t), (c.tau(a), tau), (c.a_tau(tau), a),
                 (c.K(0, tau), K), ((hi-lo)/(2*h), 1/(a**3*c.H(a))), (c.K(lo, hi)/(hi-lo), a),
                 (c.D(a), a*hyp2f1(1/3, 1, 11/6, -q*a**3))]
        errors = [float(np.max(abs(x/y-1))) for x, y in pairs]
        print(m, errors)
        limits = [7.5e-14, 9e-14, 4e-13, 5.1e-13, 2e-12, 4e-10, 3.4e-10, 4.5e-14]
        assert np.all(np.asarray(errors) < limits)
        assert np.array_equal(c.K(tau, 0), -c.K(0, tau))
    print("PASS V0")


if __name__ == "__main__":
    main()

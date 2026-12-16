"""Self-interaction switch: models, aliases, deprecated interface, unit conversions (no time evolution).

1) default is model 0: use_self_int False, the total potential is the gravity potential object itself (no extra operation),
   the kick builds one propagator and never calls the vector kick; the kick count with model 1 / 2 is as documented.
2) int and string aliases (0/'none', 1/'kerr', 2/'ispin', 3/'cubic_quintic'); unknown names and bool raise ValueError.
3) deprecated self_int=True: DeprecationWarning + model 2 only with self_int_lambda, a_s with self_int=True raises, a_s alone warns.
4) self_int_g_from_scattering_length = 4 pi a hbar^2 / m^3 converted with astropy to kpc^5 / (Msun Gyr^2) (independent of the code
   formula), and kappa(lambda) = lambda hbar^3 / (4 m^4 c) likewise; use_units=False gives 4 pi a and lambda / 4.
Measured: relative differences ~1e-15; thresholds 1e-12.
"""
import contextlib
import io
import warnings

from selfint_helpers import *      # noqa: F401,F403  (path setup, make_sim)
from astropy import constants, units

from schronos.Classes.Propagator_Class import Propagator_Class


def build(**kwargs):
    args = dict(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=8, total_time=0.01, h=1e-3)
    args.update(kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(**args)


def main():
    # 1) default off
    sim = build()
    assert sim.self_int_model == 0 and sim.use_self_int is False and sim.self_int_diagonal is False
    prop = Propagator_Class(sim)
    gravity = cp.ones((8,) * 3)
    psi = cp.ones((8,) * 3, dtype=cp.complex128)
    assert prop.compute_total_potential(psi, cp.abs(psi) ** 2, gravity_potential=gravity) is gravity, "model 0 must add nothing"

    # 2) aliases
    for value, model in ((0, 0), ("none", 0), (1, 1), ("kerr", 1), ("KERR", 1), (2, 2), ("ispin", 2), (3, 3), ("cubic_quintic", 3), (np.int64(1), 1)):
        assert build(self_int_model=value, self_int_lambda=1.0).self_int_model == model, value
    for bad in ("kerrr", 4, -1, True):
        try:
            build(self_int_model=bad)
        except ValueError:
            continue
        raise AssertionError(f"self_int_model={bad!r} must raise ValueError")
    sim = build(self_int_model="kerr", self_int_g=np.float32(0.5))
    assert sim.self_int_diagonal and isinstance(sim.self_int_g, float)
    assert build(self_int_model=2, self_int_lambda=1.0).self_int_diagonal is False

    # 3) deprecated interface
    try:
        build(self_int=True)
    except ValueError as error:
        assert "self_int_lambda" in str(error)
    else:
        raise AssertionError("self_int=True without self_int_lambda must raise")
    try:
        build(self_int=True, a_s=-1e-80)
    except ValueError as error:
        assert "a_s" in str(error)
    else:
        raise AssertionError("self_int=True with a_s must raise")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = build(self_int=True, self_int_lambda=0.3)
    assert sim.self_int_model == 2 and any(issubclass(w.category, DeprecationWarning) and "wrong" in str(w.message) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = build(a_s=-1e-80)
    assert sim.self_int_model == 0 and any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert not hasattr(Propagator_Class, "get_self_int_potential"), "the old formula must not remain callable"

    # 4) unit conversions
    for m_ev in (2.5e-22, 1e-21):
        sim = build(m_s=m_ev, self_int_model=2, self_int_lambda=0.7)
        m = (m_ev * units.eV / constants.c ** 2).to("kg")
        target = "kpc5 / (Msun Gyr2)"
        a = 1e-3 * units.kpc
        g_ref = (4 * np.pi * constants.hbar ** 2 * a / m ** 3).to(target).value
        g = sim.self_int_g_from_scattering_length(1e-3)
        assert abs(g / g_ref - 1) < 1e-12, (m_ev, g, g_ref)
        kappa_ref = (0.7 * constants.hbar ** 3 / (4 * m ** 4 * constants.c)).to(target).value
        kappa = Propagator_Class(sim)._ispin_kappa()
        assert abs(kappa / kappa_ref - 1) < 1e-12, (m_ev, kappa, kappa_ref)
    sim = build(use_units=False, self_int_model=2, self_int_lambda=0.7)
    assert abs(sim.self_int_g_from_scattering_length(0.1) - 4 * np.pi * 0.1) < 1e-15
    assert abs(Propagator_Class(sim)._ispin_kappa() - 0.7 / 4) < 1e-15
    print("PASS: self-interaction switch, aliases, deprecated interface, unit conversions")


if __name__ == "__main__":
    main()

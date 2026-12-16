"""Check: fixes in Wave_vector_class (schronos/Classes/Wave_vector_class.py), N = 16, no evolution.

    1) polarization_bases is lazy: the construction does not call generate_spin_basis, the first read calls it once and
       returns generate_spin_basis(spin); cleanup_wave_vector sets it to None,
    2) a component keeps st_deviations of the blueprint (softcopy_psi),
    3) independent_fields=True without a seed does not fail (np.random.randint(2**32) is int32 on Windows) and the
       seed is stored in .random_seed,
    4) polarization_phases and polarization_coefficients do not share memory with the arrays that were passed,
    5) get_index_multiplicities (multinomial coefficient) equals the count of distinct permutations, spin 0..7, sum 3**s,
    6) power_spectrum is validated (complex, wrong shape, non-finite, negative, all zero: ValueError); a valid spectrum gives
       the fields of the formula; a blueprint with zero mass still gives zero fields."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import sys

from itertools import combinations_with_replacement, permutations

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class
import schronos.Classes.Wave_vector_class as wv_module
from schronos.Classes.Wave_vector_class import Wave_vector_class, get_index_multiplicities


def make_sim():
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=0.01, h=0.001, use_sponge=False)


def make_vector(sim, spin, **kwargs):
    args = dict(simulation=sim, packet_type="gaussian", means=[0] * 3, st_deviations=[0.5] * 3, momenta=[0] * 3, mass=1,
                omega=1, spin=spin, random_seed=1)
    args.update(kwargs)
    with redirect_stdout(io.StringIO()):
        return Wave_vector_class(**args)


def check_copies(sim):
    phases = np.array([0.1, 0.2, 0.3])
    coefficients = np.array([1.0, 2.0, 2.0])
    wv = make_vector(sim, 1, polarization_phases=phases, polarization_coefficients=coefficients)
    kept_phases, kept_coefficients = wv.polarization_phases.copy(), wv.polarization_coefficients.copy()
    phases[:] = 9.0
    coefficients[:] = 7.0
    assert np.array_equal(wv.polarization_phases, kept_phases), "polarization_phases shares memory with the argument"
    assert np.array_equal(wv.polarization_coefficients, kept_coefficients), "polarization_coefficients shares memory"
    assert not np.shares_memory(wv.polarization_phases, phases)


def check_multiplicities():
    assert not hasattr(wv_module, "permutations"), "the unused permutations import must be removed"
    for spin in range(8):
        combos = list(combinations_with_replacement(range(3), spin))
        reference = {index: len(set(permutations(index))) for index in combos}
        result = get_index_multiplicities(combos)
        assert result == reference, f"spin {spin}"
        assert sum(result.values()) == 3 ** spin, f"spin {spin}"


def check_power_spectrum(sim):
    def vector(spectrum, **kwargs):
        return make_vector(sim, 1, independent_fields=True, random_seed=5, power_spectrum=spectrum, **kwargs)

    for name, spectrum in (("complex", lambda k: np.ones_like(k) * 1j), ("shape", lambda k: np.ones(5)),
                           ("nan", lambda k: np.where(k == 0, np.nan, 1.0)), ("inf", lambda k: np.where(k == 0, np.inf, 1.0)),
                           ("negative", lambda k: np.where(k > 1.0, -1.0, 1.0)), ("zero", lambda k: np.zeros_like(k))):
        try:
            vector(spectrum)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{name} spectrum must raise ValueError")
    k0 = 1.0
    spectrum = lambda k: np.exp(-(k / k0) ** 2)
    wv = vector(spectrum)
    blueprint = wv.wave_blueprint
    dV = np.prod(blueprint.dx)
    mass = np.sum(np.abs(blueprint.psi) ** 2) * dV
    k = np.sqrt(sum(a ** 2 for a in np.meshgrid(*[2.0 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(blueprint.psi.shape, blueprint.dx)],
                                                 indexing="ij")))
    rng = np.random.default_rng(5)
    for coefficient, phase, component in zip(wv.polarization_coefficients, wv.polarization_phases, wv.wave_vector):
        field = rng.normal(size=blueprint.psi.shape) + 1j * rng.normal(size=blueprint.psi.shape)
        field = np.fft.ifftn(np.fft.fftn(field) * np.sqrt(spectrum(k)))
        field *= np.sqrt(mass / (np.sum(np.abs(field) ** 2) * dV))
        expected = coefficient * np.exp(-1j * phase) * field * blueprint.packet_creator.momentum_propagator
        assert np.array_equal(component.psi, expected), "a valid spectrum must give the fields of the formula"
    blank = make_vector(sim, 1, packet_type="blank", independent_fields=True, random_seed=5)
    assert all(np.all(c.psi == 0) for c in blank.wave_vector), "zero blueprint mass gives zero fields"


def main():
    sim = make_sim()

    # 1) lazy polarization bases
    calls = []
    original = Wave_vector_class.generate_spin_basis.__func__

    def counted(cls, spin):
        calls.append(spin)
        return original(cls, spin)

    Wave_vector_class.generate_spin_basis = classmethod(counted)
    try:
        wv = make_vector(sim, 3)
        assert calls == [], f"construction must not build the bases, calls: {calls}"
        bases = wv.polarization_bases
        assert calls == [3], f"first read builds once, calls: {calls}"
        assert wv.polarization_bases is bases and calls == [3], "the bases are cached"
    finally:
        Wave_vector_class.generate_spin_basis = classmethod(original)
    expected = Wave_vector_class.generate_spin_basis(3)
    assert len(bases) == len(expected) and all(np.array_equal(a, b) for a, b in zip(bases, expected))
    wv.cleanup_wave_vector()
    assert wv.polarization_bases is None

    # 2) st_deviations in the components
    wv = make_vector(sim, 1)
    assert all(c.st_deviations == wv.wave_blueprint.st_deviations == [0.5] * 3 for c in wv.wave_vector)

    # 3) independent fields without a seed
    wv = make_vector(sim, 1, independent_fields=True, random_seed=None)
    assert isinstance(wv.random_seed, int) and 0 <= wv.random_seed < 2 ** 32, wv.random_seed
    check_copies(sim)
    check_multiplicities()
    check_power_spectrum(sim)
    print("PASS: lazy polarization_bases, st_deviations in components, independent_fields without a seed, copied phases and coefficients, multiplicities, power_spectrum validation")


if __name__ == "__main__":
    main()

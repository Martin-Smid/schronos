"""Check: the kick builds the dynamic propagator once when it does not depend on psi (A5).

Without self-interaction compute_total_propagator ignores psi, so one propagator serves every wave function of a kick;
with a diagonal self-interaction (kerr, cubic_quintic) every wave function needs its own;
the ispin model acts through a separate vector kick. The psi after the kick must be bitwise equal to the original
per-wave-function loop (reference below), for gravity only and with the sponge.
"""

from contextlib import redirect_stdout
from pathlib import Path
import copy
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class


def build(root, use_sponge, **self_int):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-6.0, 6.0)] * 3, N=16, total_time=0.01, h=1e-3, use_sponge=use_sponge,
                               output_root=root, **self_int)
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[1.0, 0, 0], st_deviations=[0.5] * 3,
            momenta=[2.0, 0, 0], mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7))
        sim.initialize_simulation()
    return sim


def reference_kick(evolution, wave_functions, total_density, is_first, is_last, key='full'):
    """The kick as it was before A5: one compute_total_propagator call per wave function (no sinks in this test)."""
    time_factor = evolution.coefficients[key]
    edge_factor = 0.5 if (is_first or is_last) else 1.0
    gravity_potential = evolution.propagator.compute_gravity_potential(total_density)
    for wf in wave_functions:
        dynamic = evolution.propagator.compute_total_propagator(
            density=total_density, psi=wf.psi, first_step=is_first, last_step=is_last,
            time_factor=time_factor, gravity_potential=gravity_potential)
        static_key = (key, edge_factor)
        full = dynamic * evolution.static_propagators[static_key] if static_key in evolution.static_propagators else dynamic
        wf.psi *= full


def kick_count(sim, wave_functions, first=False, last=False):
    evolution = sim.evolution
    counter = {"n": 0}
    original = evolution.propagator.compute_total_propagator

    def counted(*args, **kwargs):
        counter["n"] += 1
        return original(*args, **kwargs)

    evolution.propagator.compute_total_propagator = counted
    try:
        with redirect_stdout(io.StringIO()):
            evolution._kick_all_wave_functions(wave_functions, evolution._compute_total_density(wave_functions), first, last)
    finally:
        del evolution.propagator.compute_total_propagator
    return counter["n"]


def two_wave_functions(sim):
    first = sim.wave_functions[0]
    second = copy.copy(first)
    second.psi = first.psi * 0.5 + 0.1j * cp.roll(first.psi, 2, axis=0)
    return [first, second]


def main():
    tmp = tempfile.mkdtemp(prefix="kick_count_test_")
    try:
        for use_sponge in (False, True):
            sim = build(tmp, use_sponge)
            wave_functions = two_wave_functions(sim)
            reference = [copy.copy(wf) for wf in wave_functions]
            for wf, ref in zip(wave_functions, reference):
                ref.psi = wf.psi.copy()
            for first, last in ((False, False), (True, False), (False, True)):
                density = sim.evolution._compute_total_density(reference)
                reference_kick(sim.evolution, reference, density, first, last)
                assert kick_count(sim, wave_functions, first, last) == 1, "without self-interaction one propagator per kick"
                for wf, ref in zip(wave_functions, reference):
                    assert wf.psi.dtype == ref.psi.dtype and bool(cp.array_equal(wf.psi, ref.psi)), \
                        f"psi after the kick differs (sponge={use_sponge}, first={first}, last={last})"

        sim = build(tmp, False, self_int_model="kerr", self_int_g=1e-12)
        wave_functions = two_wave_functions(sim)
        assert kick_count(sim, wave_functions) == len(wave_functions), "with a diagonal self-interaction one propagator per wave function"
        sim = build(tmp, False, self_int_model="ispin", self_int_lambda=1e-100)
        wave_functions = two_wave_functions(sim)
        assert kick_count(sim, wave_functions) == 1, "ispin: the diagonal propagator does not depend on psi, one per kick"
        print("PASS: one total propagator per kick without self-interaction (bitwise equal psi), one per wave function with kerr")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

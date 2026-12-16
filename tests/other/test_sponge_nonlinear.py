"""Sponge energy for a uniform field after an edge kick, using independent NumPy functionals."""
import sys
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos import Simulation_Class, Wave_vector_class


def energy(psi, model, g):
    dx = 10 / 64
    k = 2 * np.pi * np.fft.fftfreq(64, d=dx)
    kinetic = 0.5 * dx / 64 * np.sum(k**2 * abs(np.fft.fft(psi))**2)
    rho = abs(psi)**2
    if model == 2:
        # lambda = 1, hbar/m = m = c = 1, hence kappa = 1/4.
        u = -(abs((psi**2).sum(0))**2 + 2 * rho.sum(0)**2) / 8
    else:
        u = g * rho**2 / 2
        if model == 3:
            u += 0.6 * rho**3 / 3
    return kinetic + dx * u.sum()


def check(folder, model, g, h):
    sim = Simulation_Class(
        dim=1,
        boundaries=[(-5., 5.)],
        N=64,
        total_time=0.008,
        h=h,
        use_gravity=False,
        use_units=False,
        use_sponge=True,
        sponge_V0=0.6,
        self_int_model=model,
        self_int_g=g,
        self_int_g5=0.6 if model == 3 else 0.,
        self_int_lambda=1. if model == 2 else 0.,
        output_root=folder,
    )
    amplitudes = [1., 0.3 + 0.4j] if model == 2 else [1.]
    for _ in amplitudes:
        sim.add_wave_vector(Wave_vector_class(
            simulation=sim,
            packet_type="gaussian",
            means=[0],
            st_deviations=[1.],
            momenta=[0],
            mass=1,
            omega=1,
            spin=0,
            desired_soliton_mass=1.,
        ).wave_vector)
    sim.initialize_simulation()
    waves = sim.wave_functions
    assert len(waves) == len(amplitudes)
    before = np.repeat(np.array(amplitudes, dtype=complex)[:, None], 64, axis=1)
    for w, field in zip(waves, before):
        w.psi = cp.asarray(field)
    sim.evolution._step = 0
    sim.evolution._kick_all_wave_functions(waves, sum(w.calculate_density() for w in waves), True, False)
    after = np.stack([cp.asnumpy(w.psi) for w in waves])
    # i-SPin rotates after attenuation. Remove only the amplitude change
    # at fixed final polarization, using the independent norm invariant.
    if model == 2:
        before = after * (np.linalg.norm(before, axis=0) / np.linalg.norm(after, axis=0))
    expected = energy(before, model, g) - energy(after, model, g)
    assert abs(expected) > 1e-8, "inactive sponge"
    # 64 FP64 cells and energies of order ten, including FFT and reduction error.
    np.testing.assert_allclose(sim.E_diss_sponge_total, expected, rtol=0, atol=1e-11,
                               err_msg=f"model={model}, g={g}, h={h}")


def main():
    with tempfile.TemporaryDirectory() as folder:
        for h in (0.004, 0.002):
            for model, g in [(0, 0.), (1, 1.), (1, -1.), (3, 0.5), (2, 0.)]:
                check(folder, model, g, h)
    print("PASS: linear, Kerr (+/-), cubic-quintic and vector sponge energy at two steps")
    return True


if __name__ == "__main__":
    main()

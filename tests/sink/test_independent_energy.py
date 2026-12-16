"""Independent discrete energies across ULDM absorption and in a closed harmonic trap.

The first check measures the energy removed from the simulated degrees of
freedom, not radiated energy. The second isolates conservative time integration.
Both use code units (G = hbar/m = c = 1).
"""
import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function


N, L, SIGMA, G_KERR = 9, 7.2, 0.9, -1.7
EPS = np.finfo(float).eps


def add_field(sim, psi):
    wave = Wave_function(
        simulation=sim,
        packet_type="blank",
        means=[0.0] * sim.dim,
        st_deviations=[1.0] * sim.dim,
        momenta=[0.0] * sim.dim,
    )
    wave.psi = cp.asarray(psi, dtype=cp.complex128)
    sim.wave_functions.append(wave)
    return wave


def state(wave, sink):
    return tuple(cp.asnumpy(a) for a in (wave.psi, sink.mass_bh, sink.positions, sink.velocities))


def energies(psi, masses, positions, velocities):
    # Odd N avoids the ambiguous Nyquist mode. Explicit DFT on the sampled
    # grid, with physical coordinates rather than phases relative to the box.
    dv = (L / N) ** 3
    x = L * (np.arange(N) / N - 0.5)
    k = (2 * np.pi / L) * (np.arange(N) - N // 2)
    dft = np.exp(-1j * np.outer(k, x))

    def transform(a):
        return np.einsum("ia,jb,kc,abc->ijk", dft, dft, dft, a, optimize=True) * dv

    def total(a):
        return math.fsum(a.ravel())

    modes = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1)
    k2 = np.sum(modes ** 2, axis=-1)
    green = np.zeros_like(k2)
    green[k2 > 0] = -4 * np.pi / k2[k2 > 0]
    rho = np.abs(psi) ** 2
    rho_k = transform(rho)
    sink_k = np.exp(-0.5 * SIGMA ** 2 * k2) * sum(
        m * np.exp(-1j * (modes @ pos)) for m, pos in zip(masses, positions)
    )
    # Two equal-width Gaussian sinks. Count each self term with weight
    # one half, the distinct pair once, including the mean-density correction.
    separation = positions[1] - positions[0]
    r = np.linalg.norm(separation - L * np.rint(separation / L))
    self_energy = -np.dot(masses, masses) / (2 * math.sqrt(math.pi) * SIGMA)
    pair = -masses.prod() * (math.erf(r / (2 * SIGMA)) / r + 2 * np.pi * r**2 / (3 * L**3))
    # External potential A cos(k0 x). The Gaussian average is analytic.
    k0 = 2 * np.pi / L
    static_grid = total(rho * np.cos(k0 * x[:, None, None])) * dv
    static_sink = np.dot(masses, np.cos(k0 * positions[:, 0])) * np.exp(-0.5 * (SIGMA * k0)**2)
    return {
        "dK_waves": total(k2 * np.abs(transform(psi))**2) / (2 * L**3),
        "dK_sink": total(masses[:, None] * velocities**2) / 2,
        "dW_grid_self": total(green * np.abs(rho_k)**2) / (2 * L**3),
        "dW_cross": total(green * (rho_k.conj() * sink_k).real) / L**3,
        "dW_sink_self": self_energy + pair,
        "dW_static": 0.7 * (static_grid + static_sink),
        "dU_self": G_KERR * total(rho**2) * dv / 2,
    }


def absorption(directory):
    sim = Simulation_Class(
        dim=3,
        boundaries=[(-L / 2, L / 2)] * 3,
        N=N,
        total_time=0.04,
        h=0.004,
        order_of_evolution=2,
        use_gravity=True,
        use_units=False,
        use_sponge=False,
        static_potential=lambda s: 0.7 * cp.cos(2 * cp.pi * s.grids[0] / L),
        self_int_model="kerr",
        self_int_g=G_KERR,
        output_root=directory,
    )
    x, y, z = (2 * cp.pi * a / L for a in sim.grids)
    wave = add_field(sim, (0.32 + 0.08 * cp.cos(x) + 0.05 * cp.sin(y)) * cp.exp(1j * (x + z)))
    sink = SinkNBody(
        simulation=sim,
        N_sinks=2,
        initial_masses=[5.0, 3.0],
        initial_positions=[[0.4, -0.5, 0.3], [2.4, 1.1, -0.2]],
        initial_velocities=[[0.1, 0.2, 0.15], [-0.3, 0.1, 0.25]],
        softening_bh=SIGMA,
        smooth_force=True,
    )
    sink.uldm_model = "area"
    sink.uldm_to_reservoir = False
    sink.uldm_cross_section_scale = 1.0
    sim.add_baryons(sink)
    sim.sink_accretion = sim.sink_accretion_uldm = sim.audit_energy_events = True
    sim.initialize_simulation()
    evo = sim.evolution
    evo.sink_system = sink
    evo.scribe.snapshot_directory = directory

    before = state(wave, sink)
    evo._perform_sink_accretion(sim.wave_functions)
    after = state(wave, sink)
    with (Path(directory) / "energy_events.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["event"] for r in rows] == ["uldm_absorption"]
    row = rows[0]
    assert np.all(after[1] > before[1])
    assert not cp.any(sink.mass_res)
    initial, final = energies(*before), energies(*after)
    delta = {key: final[key] - initial[key] for key in initial}
    # Linear reduction error budget for two snapshots and seven terms.
    scale = math.fsum(abs(v) for e in (initial, final) for v in e.values())
    tol = 32 * EPS * N**3 * scale
    for key, expected in delta.items():
        assert abs(expected) > 1000 * tol, (key, expected, tol)
        assert abs(float(row[key]) - expected) < tol, (key, row[key], expected, tol)
    mech = math.fsum(delta.values())
    assert abs(mech) > 1000 * tol
    for key, expected in (("dE_mech", mech), ("dE_ledger", -mech), ("dL_uldm", -mech),
                          ("sum", 0.0), ("dK_nonsink_baryons", 0.0), ("dU_iso", 0.0)):
        assert abs(float(row[key]) - expected) < tol, (key, row[key], expected, tol)
    assert abs(float(sink.E_diss_uldm_total) + mech) < tol
    print(f"ULDM absorption: dE={mech:.8g}, dU_self={delta['dU_self']:.8g}, budget={tol:.2g}")


def oscillator(directory, steps_per_period):
    # A coherent state in V=x^2/2. For a quadratic Hamiltonian the Wigner
    # second moments advance exactly by the classical KDK matrix. Its powers
    # give the finite-step energy oscillation including any finite-window slope.
    n, length, periods = 72, 24.0, 4
    h = 2 * np.pi / steps_per_period
    sim = Simulation_Class(
        dim=1,
        boundaries=[(-length / 2, length / 2)],
        N=n,
        total_time=periods * 2 * np.pi,
        h=h,
        order_of_evolution=2,
        use_gravity=False,
        use_units=False,
        use_sponge=False,
        static_potential=lambda s: 0.5 * s.grids[0]**2,
        output_root=directory,
    )
    x = length * (np.arange(n) / n - 0.5)
    wave = add_field(sim, np.pi**(-0.25) * np.exp(-0.5 * (x - 1)**2 + 0.5j * x))
    sim.initialize_simulation()
    t = np.arange(0, periods * steps_per_period + 1, steps_per_period // 16)
    measured = []
    k = (np.arange(n) - n // 2) * (2 * np.pi / length)
    dft = np.exp(-1j * np.outer(k, x))
    # Each call closes the final half kick. Avoid sampling staggered states.
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(t[-1] + 1):
            if i:
                sim.evolution._evolve_order_2(sim.wave_functions, wave.calculate_density(), True, True, False)
            if i % (steps_per_period // 16) == 0:
                psi = cp.asnumpy(wave.psi)
                measured.append(length / (2 * n) * (math.fsum(abs(x * psi)**2)
                                                    + math.fsum(abs(k * (dft @ psi))**2) / n))
    phase = 2 * np.arcsin(h / 2) * t
    c, s = np.cos(phase), np.sin(phase)
    q = np.sqrt(1 - h**2 / 4)
    # M^j = [[c,s/q],[-q*s,c]], centroid (1,1/2), covariance I/2.
    reference = ((c + 0.5 * s/q)**2 + (0.5 * c - q*s)**2
                 + c**2 + 0.5 * s**2 * (q**2 + q**-2)) / 2
    # The Gaussian tails beyond |x|=12 and |k|=3*pi are negligible.
    # Allow linear FP64 accumulation over all steps and transforms.
    budget = 32 * EPS * n * t[-1] * reference[0]
    error = np.asarray(measured) - reference
    assert np.max(abs(error)) < budget, (h, np.max(abs(error)), budget)
    tau = (t - t.mean()) / steps_per_period
    slope = np.dot(tau, measured) / np.dot(tau, tau)
    expected_slope = np.dot(tau, reference) / np.dot(tau, tau)
    assert abs(slope - expected_slope) <= budget * abs(tau).sum() / np.dot(tau, tau)
    envelope = np.max(abs(measured - reference[0]))
    print(f"Oscillator h={h:.5g}: envelope={envelope:.3g}, slope={slope:.3g}/period")
    return envelope


def main():
    with tempfile.TemporaryDirectory(prefix="schronos_energy_") as directory:
        absorption(directory)
        coarse, fine = (oscillator(directory, steps) for steps in (288, 576))
        assert 3.9 < coarse / fine < 4.1, (coarse, fine)
    print("PASS: independent absorption energies and closed oscillator energy history")
    return True


if __name__ == "__main__":
    main()

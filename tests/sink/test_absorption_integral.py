"""Integrated Hui absorption against SI flux and prescribed exposure for a periodic plane wave.

This checks the discrete weak-absorption limit without gravitational focusing.
The first pulse also checks the minimum-image Gaussian on both sides of a box edge.
"""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cupy as cp
import numpy as np
from astropy import constants as const, units as u

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_function_class import Wave_function


N, LENGTH, STEPS = 16, 16.0, 10
MASS, RHO, BOSON = 2e9, 1e4, 2.5e-22  # Msun, Msun/kpc^3, eV/c^2
POSITION, SIGMA = (-7.65, 1.1, -0.4), 2.0  # kpc
DX = LENGTH / N
EPS = np.finfo(float).eps


def incident_rate():
    """Hui et al. (2017), Eq. 55. The wave speed follows from the imposed wavelength."""
    mass = (BOSON * u.eV / const.c**2).si
    gm = const.G * (MASS * u.Msun).si
    speed = const.h / (mass * (LENGTH * u.kpc).si)
    density = (RHO * u.Msun / u.kpc**3).si
    alpha = (2 * np.pi * gm * mass / (const.hbar * speed)).to_value(u.one)
    rate = 32 * np.pi**2 * gm**3 * mass * density / (
        const.hbar * const.c**3 * speed * -np.expm1(-alpha)
    )
    return rate.to_value(u.Msun / u.Gyr)


def first_pulse(rate, h):
    # Find the closest of three images along each axis independently.
    axis = DX * np.arange(N) - LENGTH / 2
    distances = [
        np.min([(axis - x + shift)**2 for shift in (-LENGTH, 0, LENGTH)], axis=0)
        for x in POSITION
    ]
    r2 = sum(np.meshgrid(*distances, indexing="ij"))
    w = np.exp(-r2 / (2 * SIGMA**2))
    w /= math.fsum(w.flat) * DX**3
    return -RHO * np.expm1(-rate * h * w / RHO)


def exposure(h, rate):
    duration = STEPS * h
    intervals, losses = [], []
    with tempfile.TemporaryDirectory() as output, redirect_stdout(io.StringIO()):
        sim = Simulation_Class(
            dim=3,
            boundaries=[(-LENGTH / 2, LENGTH / 2)] * 3,
            N=N,
            total_time=duration,
            h=h,
            order_of_evolution=2,
            use_gravity=False,
            use_sponge=False,
            self_int=False,
            m_s=BOSON,
            output_root=output,
        )
        sim.sink_accretion = sim.sink_accretion_uldm = True
        wf = Wave_function(
            sim,
            packet_type="blank",
            means=[0, 0, 0],
            st_deviations=[1.0] * 3,
            momenta=[0, 0, 0],
        )
        wf.psi = np.sqrt(RHO) * cp.exp(2j * np.pi * sim.grids[0] / LENGTH)
        sim.wave_functions.append(wf)
        sink = SinkNBody(
            simulation=sim,
            N_sinks=1,
            initial_masses=[MASS],
            initial_positions=[list(POSITION)],
            initial_velocities=[[0.0] * 3],
        )
        sink.uldm_model = "hui"
        sink.uldm_kernel_sigma = SIGMA
        sink.uldm_cross_section_scale = 1.0
        sim.add_baryons(sink)
        sim.initialize_simulation()
        absorb = sink.accrete_from_uldm

        def observe(wave_functions, dt):
            intervals.append(float(dt))
            before = cp.asnumpy(wf.psi)
            result = absorb(wave_functions, dt)
            after = cp.asnumpy(wf.psi)
            # Cellwise difference of squares without subtracting two large box totals.
            losses.append(np.real((before - after) * np.conj(before + after)))
            return result

        with patch.object(sink, "accrete_from_uldm", observe):
            sim.evolve(save_every=STEPS, diagnostics_every=STEPS)
        gain = math.fsum([float(sink.mass_bh[0]), -MASS, float(sink.mass_bh_pending[0])])

    assert len(intervals) == STEPS, intervals
    field_loss = math.fsum(float(x) for loss in losses for x in loss.flat) * DX**3
    expected = rate * duration  # Never derived from the observed intervals.
    first = first_pulse(rate, h)
    spatial_error = np.abs(losses[0] - first).sum() * DX**3 / (rate * h)
    print(f"h={h:g} Gyr, sum dt={math.fsum(intervals):g}, gain={gain:.9g}, "
          f"cell loss={field_loss:.9g}, SI={expected:.9g} Msun, first-pulse L1={spatial_error:.2e}")

    # Eight ulps per cell per absorption for exp and complex amplitude rounding.
    # Peak fractional depletion is < 3e-8 and the relative BH growth < 2e-11.
    quant = 8 * EPS * RHO * LENGTH**3 * STEPS / expected
    assert quant < 1e-4 and STEPS * first.max() / RHO < 3e-8 and expected / MASS < 2e-11
    tol = quant + 1e-6  # allow weak changes in density, velocity and mass during exposure
    assert abs(gain / expected - 1) < tol, "integrated sink gain disagrees with incident flux"
    assert abs(field_loss / expected - 1) < tol, "integrated field loss disagrees with incident flux"
    assert spatial_error < tol, "incorrect first-pulse kernel or exposure"
    assert all(abs(dt - h) <= 16 * EPS * h for dt in intervals), intervals
    assert abs(math.fsum(intervals) - duration) <= 16 * EPS * duration
    return gain, tol


def main():
    rate = incident_rate()
    full, full_tol = exposure(1e-3, rate)
    half, half_tol = exposure(5e-4, rate)
    assert abs(full / (2 * half) - 1) < (full_tol + half_tol) / (1 - half_tol)
    print("PASS: integrated Hui absorption at full and half exposure")
    return True


if __name__ == "__main__":
    main()

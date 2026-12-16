"""Check: the energy booked for the sponge uses the density convention rho = |multiplicity * psi|^2 (Evolution._book_sponge_energy).

Regression test for the review finding that the sink-free branch used |psi|^2 and an unweighted kinetic term, so a field with
multiplicity n was booked as if n = 1 (the sink branch, through Diagnostics, was already correct).

The sponge only damps psi (factor d = exp(dt Im V_s / h_bar_tilde)); the code books the energy it removed. Mass and momentum
removed by the sponge are NOT booked anywhere (only E_diss_sponge_total exists), so there is nothing to test for them.

 1 gravity off, two independent components: scaling every multiplicity by 2 gives exactly 4 times the booked energy (K ~ n^2)
 2 gravity on, components of multiplicity (2, 1) with different psi: the booked value equals the independent difference
   E(psi / d) - E(psi) computed through Diagnostics.compute_energy (the branch with sinks uses it), to 1e-9
 3 gravity on: the self-gravity part scales as n^4 (a second consistency check of the density convention)"""

from contextlib import redirect_stdout
from pathlib import Path
import io
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

N, BOX, H = 16, 6.0, 0.002


def build(use_gravity):
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=H, h=H, use_sponge=True, use_gravity=use_gravity,
                               use_units=True, self_int=False)
        sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1, spin=0,
                                              desired_soliton_mass=5.0e7, random_seed=1))
        sim.initialize_simulation()
    return sim


def fields(sim, multiplicities):
    """Two independent fields with amplitude at the sponge (random phases and moduli), the given multiplicities."""
    rng = np.random.default_rng(3)
    out = []
    for n, scale in zip(multiplicities, (1.0, 0.6)):
        psi = scale * (rng.normal(size=(N,) * 3) + 1j * rng.normal(size=(N,) * 3)) * 30.0
        wf = sim.wave_functions[0].softcopy_psi(cp.asarray(psi), multiplicity=n)
        out.append(wf)
    return out


def booked(sim, wfs):
    """Call the bookkeeping as the kick does: psi is the damped state, total_density / potential belong to the state BEFORE the damping."""
    evo = sim.evolution
    sim.E_diss_sponge_total = 0.0
    damping = cp.exp(H * cp.imag(sim.sponge_potential).astype(cp.float64) / sim.h_bar_tilde)
    damped = [wf.psi for wf in wfs]
    for wf in wfs:
        wf.psi = wf.psi / damping
    density = evo._compute_total_density(wfs)
    for wf, psi in zip(wfs, damped):
        wf.psi = psi
    potential = evo.propagator.compute_gravity_potential(density) if sim.use_gravity else cp.zeros_like(density)
    evo._book_sponge_energy(wfs, H, density, potential)
    return float(sim.E_diss_sponge_total)


def reference(sim, wfs):
    """E(psi / d) - E(psi) from Diagnostics (K + W + U_iso of the grid), independent of the branch under test."""
    evo = sim.evolution
    damping = cp.exp(H * cp.imag(sim.sponge_potential).astype(cp.float64) / sim.h_bar_tilde)
    after = evo._grid_energy(wfs)
    saved = [wf.psi for wf in wfs]
    for wf in wfs:
        wf.psi = wf.psi / damping
    before = evo._grid_energy(wfs)
    for wf, psi in zip(wfs, saved):
        wf.psi = psi
    return before - after


def main():
    sim = build(use_gravity=False)
    one, two = booked(sim, fields(sim, (1, 1))), booked(sim, fields(sim, (2, 2)))
    print(f"1 gravity off: multiplicities (1, 1) -> {one:.6e}, (2, 2) -> {two:.6e}, ratio {two / one:.12f}")
    assert one > 0.0 and abs(two / one - 4.0) <= 1.0e-9, "the booked sponge energy must scale with multiplicity^2 (K only)"

    sim = build(use_gravity=True)
    wfs = fields(sim, (2, 1))
    value, expected = booked(sim, wfs), reference(sim, wfs)
    print(f"2 gravity on, multiplicities (2, 1): booked {value:.9e}, independent E(psi/d) - E(psi) {expected:.9e}, "
          f"relative difference {abs(value - expected) / abs(expected):.1e}")
    assert abs(value - expected) <= 1.0e-9 * abs(expected), "the booked sponge energy must equal the diagnostic energy difference"

    # 3 the n = 1 values with the SAME densities: rho = n^2 |psi|^2 means psi -> n psi for the field energies (K and W are
    # functions of n * psi), so (n = 2, psi) must give the same as (n = 1, 2 psi)
    a = booked(sim, fields(sim, (2, 2)))
    b_wfs = fields(sim, (1, 1))
    for wf in b_wfs:
        wf.psi = 2.0 * wf.psi
    b = booked(sim, b_wfs)
    print(f"3 gravity on: multiplicity 2 with psi vs multiplicity 1 with 2 psi: {a:.9e} vs {b:.9e}")
    assert abs(a - b) <= 1.0e-9 * abs(b), "a multiplicity n must act like the amplitude n * psi"
    print("PASS: the sponge energy follows the density convention |multiplicity * psi|^2")


if __name__ == "__main__":
    main()

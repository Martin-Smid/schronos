"""With the default include_uldm=False the ULDM density never enters sink formation, even when the wave functions are passed.

The seed, the threshold and the gas excess that the sink consumes use only the baryon density (gas + particles).
a) ULDM above the threshold, gas far below it: no sink, the gas stays untouched (bitwise), no mass is created or lost.
b) gas above the threshold, ULDM on top: the sink takes exactly (rho_gas - threshold) dV, not a ULDM-inflated excess.
(include_uldm=True is the explicit opt-in to the old behaviour; test_sink_formation.py j) covers it.)"""

from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cupy as cp
import numpy as np

from test_sink_formation import N_GRID, UldmStub, build_dense_cell, output_dirs, quiet
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

THRESHOLD = 1.0e5
ULDM_PEAK = 2.0e5


def form(rho_cell):
    uldm = np.zeros((N_GRID,) * 3)
    uldm[16, 16, 16] = ULDM_PEAK
    sim, gas, _ = build_dense_cell(dict(density_threshold=THRESHOLD), rho_cell=rho_cell)
    rho0 = gas.rho.copy()
    mass0 = float(gas.rho.sum()) * float(sim.dV)
    with quiet():
        created = sim.evolution._check_and_form_sinks(0, [UldmStub(cp.asarray(uldm))])
    sinks = [s for s in sim.baryonic_matter if isinstance(s, SinkNBody)]
    sink_mass = sum(float(s.masses.sum()) for s in sinks)
    mass1 = float(gas.rho.sum()) * float(sim.dV) + sink_mass
    return sim, gas, rho0, mass0, mass1, sink_mass, created


def check_gas_below_threshold():
    sim, gas, rho0, mass0, mass1, sink_mass, created = form(rho_cell=2.0e4)
    print(f"a) gas 2e4 + ULDM 2e5 (threshold 1e5): sink mass {sink_mass:.4e}, gas changed: {not bool(cp.all(gas.rho == rho0))}")
    assert bool(cp.all(gas.rho == rho0)) and sink_mass == 0.0, "the sink consumed gas that is below the threshold"
    assert abs(mass1 - mass0) <= 1.0e-12 * mass0


def check_gas_above_threshold():
    sim, gas, rho0, mass0, mass1, sink_mass, created = form(rho_cell=3.0e5)
    expected = (3.0e5 - THRESHOLD) * float(sim.dV)
    print(f"b) gas 3e5 + ULDM 2e5: sink mass {sink_mass:.6e}, expected (rho_gas - threshold) dV = {expected:.6e}")
    assert created is True and abs(sink_mass - expected) <= 1.0e-12 * expected, "the sink took the ULDM-inflated excess"
    assert abs(mass1 - mass0) <= 1.0e-12 * mass0, "gas + sink mass not conserved"


def main():
    try:
        check_gas_below_threshold()
        check_gas_above_threshold()
    finally:
        for directory in output_dirs:
            shutil.rmtree(directory, ignore_errors=True)
    print("PASS: with the default include_uldm=False the ULDM density does not enter sink formation")


if __name__ == "__main__":
    main()

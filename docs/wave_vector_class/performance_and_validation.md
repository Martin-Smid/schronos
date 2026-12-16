# Performance and validation

(wv-cost)=
## Construction cost

The constructor builds a blueprint and one complex grid per component.
Each complex128 grid uses $16N^{\mathrm{dim}}$ bytes. Shared-profile
initialization multiplies the blueprint by a phase and amplitude for each
component. Independent initialization generates two real noise grids per
component and performs a forward and inverse FFT when given a spectrum.
Reading `polarization_bases` for the first time also constructs and caches
$2s+1$ tensors with $3^s$ entries each.

(wv-example)=
## Check the initial components

This example initializes a spin-1 Gaussian with a fixed seed and compares
its density with the blueprint density.

```python
import numpy as np
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class

sim = Simulation_Class(
    dim=3, boundaries=[(-9.6, 9.6)] * 3, N=32,
    total_time=0.01, h=1e-3, m_s=2.5e-22,
)
vector = Wave_vector_class(
    simulation=sim, spin=1, packet_type="gaussian",
    means=[0, 0, 0], st_deviations=[0.5] * 3,
    momenta=[0.2, 0, 0], random_seed=7,
)
assert vector.m_values == (-1, 0, 1)
rho = sum(np.abs(component.psi) ** 2 for component in vector.wave_vector)
np.testing.assert_allclose(rho, np.abs(vector.wave_blueprint.psi) ** 2)
sim.add_wave_vector(vector)
```

(wv-tests)=
## Tests

The spin scripts in `tests/spin/` run separately from `tests/run_all.py`.
See `tests/spin/README.md` for their execution commands.

| Script | Covers |
|---|---|
| `test_spin_basis.py` | the polarization tensors of `generate_spin_basis`, $s=0\dots4$: orthonormal, symmetric, traceless, eigenstates of $J_z$ and $J^2$, $J_+$ with Condon–Shortley phases (pure NumPy) |
| `test_spin_rotation_invariance.py` | mixing the $2s+1$ components with a unitary matrix leaves the evolution unchanged ($s=1,2$, 100 steps), with a non-mixed control |
| `test_spin_scalar_reduction.py` | a spin-$s$ vector whose components share one profile evolves exactly like the scalar field ($s=1,2,3$) |
| `test_spin_independent_fields.py` | `independent_fields=True`: density statistics, mass fractions, seed reproducibility, uncorrelated components, momentum factor applied once, `power_spectrum`, the default path unchanged |
| `test_spin_granule_statistics.py` | density granule statistics of $n=2s+1$ independent white Gaussian components against the analytic $\Gamma(n,1/n)$ distribution, unchanged under free evolution; it also prints what the amplitudes of the default path give |
| `test_spin_correlated_fields.py`, `test_spin_textured_fields.py` | field generators for correlated and textured multi-component fields (see `tests/spin/README.md`), not `Wave_vector_class` |
| `tests/other/test_wave_vector_fixes.py` | `polarization_bases` is lazy (not built by the constructor, built once on the first read, equal to `generate_spin_basis(s)`, `None` after cleanup), components keep `st_deviations`, `independent_fields=True` without a seed works and stores the seed, the stored phases and coefficients do not share memory with the arguments, `get_index_multiplicities` equals the count of distinct permutations ($s=0$ to 7, sum $3^s$), `power_spectrum` validation and the fields of a valid spectrum |
| `tests/other/test_sim_class_inputs.py` | a vector made with `packet_type="gaussian"` has `num_steps` of the simulation, its field has the grid shape and is finite |

(wv-runs)=
## Restarting a run

Checkpoints carry the evolved component arrays and the recorded wave-vector
seeds. Restart through the [checkpoint workflow](sim-from-checkpoint).
The spectrum callable belongs to the initialization script.

(wv-unverified)=
## Reproducibility

Use the same simulation inputs and explicit seeds to reconstruct the initial
fields. For independent fields, also keep the spectrum callable and its
parameters. Cross-version bitwise equality is outside the seed reproducibility
checks.

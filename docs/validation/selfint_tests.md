# Self-interaction

The models (`self_int_model`: none, kerr, ispin, cubic_quintic), their equations and the units are described on [Self-interaction of the wave functions](../self_interaction.md).
They are tested against exact or analytic results, in 1D:

| Test | Checks |
|---|---|
| {gh}`tests/ULDM/test_selfint_models.py` | switch, aliases, deprecated interface, unit conversion of the scattering length (no evolution) |
| {gh}`tests/ULDM/test_selfint_kerr.py` | homogeneous phase rotation, Bogoliubov dispersion, bright soliton, soliton collision |
| {gh}`tests/ULDM/test_selfint_ispin.py` | exact vector kick against an independent ODE integration; one component equals Kerr with $g=-3\kappa$ |
| {gh}`tests/ULDM/test_selfint_conservation.py` | norm, energy, U(1) invariance, convergence order for orders 2, 4, 6 |
| `tests/ULDM/optics/test_optics_kerr_*.py` | Kerr soliton, self-phase modulation, collisions, 2D Townes soliton: [Optics and lasers](optics.md) |

Not validated: the relation of the coupling to a physical axion decay constant or scattering length (stated on the physics page).

# Validation and tests

Every test is a plain Python script that prints `PASS` or raises an error; no test framework is needed. Tests need the GPU environment of the solver (CuPy).

```
python tests/run_all.py                      # both registered suites, including long GPU tests
python tests/run_all.py --suite regression
python tests/run_all.py --suite validation
python tests/run_all.py --list               # list checks without loading CuPy
python tests/ULDM/test_lho_analytic.py       # any single test, from the repository root
```

Run scripts marked `standalone` in the [catalogue](../tests_catalog.md) separately.

## Reference solutions

| Part | Reference | Page |
|---|---|---|
| Schrödinger solver | exact harmonic oscillator, 1D to 3D | [Harmonic oscillator](lho.md) |
| Schrödinger solver as a paraxial-beam solver | textbook beam, lens, grating, waveguide and Kerr results | [Optics and lasers](optics.md) |
| Self-interaction | Bogoliubov dispersion, sech soliton, plane-wave phase, ODE | [Self-interaction](selfint_tests.md) |
| Gas hydrodynamics | exact Riemann solution, Sedov similarity solution, Rayleigh equation | [Gas hydrodynamics](gas_hydro.md) |
| Other codes | same initial condition in jaxion and PyUltraLight | [Cross-code comparison](cross_code.md) |
| Everything else (particles, sinks, solitons, Poisson, restart, ...) | see the catalogue | [Test catalogue](../tests_catalog.md) |

The bitwise regression references (a maintainer tool, not part of this distribution) check that a code change does not alter results at all; they are
not physics validation. See [Performance notes](../performance_notes.md) for run times.

Each class page also has its own *Performance and validation* page with the checks of that class.

```{toctree}
:maxdepth: 1
:hidden:

lho
optics
selfint_tests
gas_hydro
cross_code
../tests_catalog
```

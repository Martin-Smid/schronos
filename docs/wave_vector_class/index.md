(wv-class)=
# Wave vector

{py:class}`Wave_vector_class <schronos.Classes.Wave_vector_class.Wave_vector_class>` (`schronos/Classes/Wave_vector_class.py`) builds the initial state of an ultralight field of integer spin $s$: $2s+1$ complex components
$\psi_m$ ($m=-s,\dots,s$), each a {py:class}`Wave_function <schronos.Classes.Wave_function_class.Wave_function>` ([Wave function](../wave_function_class/index.md)) that the solver propagates separately. `spin=0` is the ordinary scalar field (one component). It is the object that is passed to
`Simulation_Class.add_wave_vector` ([Simulation](sim-add-wave-vector)). This reference gives the constructor, how the components are made from one profile, the spin basis, the random numbers and the life cycle.

| Page | Content |
|---|---|
| this page | purpose, creation, constructor, attributes, methods, life cycle |
| [Spin basis and components](spin_basis.md) | the polarization tensors, the amplitudes and phases, the two generators of the components, random numbers and seeds |
| [Performance and validation](performance_and_validation.md) | cost, construction cost, a runnable example, and test coverage |

See also: [Wave function](wf-class) (the blueprint and the components), [Simulation](sim-add-wave-vector) (`add_wave_vector` sums vectors of the same spin; `initialize_simulation` collects the components), [Time evolution](ev-class), [Scribe run_config](scr-run-config) (the recorded seeds), `tests/spin/README.md` (the spin test scripts).

(wv-purpose)=
## What a wave vector is

A **wave function** is one complex field $\psi(\mathbf x)$ on the grid. A **wave vector** of spin $s$ is a tuple of $2s+1$ such fields, the amplitudes of the field along the polarization tensors $e^{(m)}$ of spin $s$:

$$
\Psi_{i_1\dots i_s}(\mathbf x)=\sum_{m=-s}^{s}\psi_m(\mathbf x)\,e^{(m)}_{i_1\dots i_s},\qquad
\rho(\mathbf x)=\sum_m\lvert\psi_m(\mathbf x)\rvert^2 .
$$

The tensors are orthonormal, so the density is the sum of the component densities, and the solver stores and propagates only the $2s+1$ amplitudes $\psi_m$: the tensor components $\Psi_{i_1\dots i_s}$ are never built during a run. Every component is a `Wave_function`. Gravity and the density-based self-interaction use the total density. The `ispin` self-interaction also couples the fields through a quadratic combination of the complex amplitudes ([Self-interaction](../self_interaction.md)).

Spin is an integer: the class raises `TypeError` for `1.5`, `True` and `"1"` and `ValueError` for `-1`; NumPy integers are accepted. `spin=0` has one component; the basis tensor is the number 1.

(wv-creation)=
## Creation and life cycle

1. `Wave_vector_class(spin=..., simulation=..., packet_type=..., ...)`: validates `spin`; creates **one** `Wave_function` from the remaining keywords (`wave_blueprint`, [packet types and rescaling](wf-packets)); draws or reads the polarization amplitudes and phases; creates the $2s+1$ components with `softcopy_psi` ([components](wv-components)). The result is the list `wave_vector` (ordered by $m$), a plain attribute.
2. `sim.add_wave_vector(v)` ([Simulation](sim-add-wave-vector)) copies the list `v.wave_vector[:]` into `sim.wave_vectors[spin]`, or **adds** its components to the existing list of the same spin with `psi +=` in place; it records `{"spin", "seed"}` in `sim.wave_vector_seeds`. The list is copied, the component objects are shared: the in-place sum also changes the components of the first vector that was added.
3. `sim.initialize_simulation()` ([Initialization](sim-initialize)) concatenates the lists by spin, in the order the spins were first added and by $m$ inside a spin, into `sim.wave_functions` and empties `sim.wave_vectors`. The position in this list is the index $i$ in the file names `wf_<i>_snapshot_...`.
4. `v.cleanup_wave_vector()` is optional: no library code calls it. It drops the vector's references to its components and blueprint, runs garbage collection and releases unused blocks of the default CuPy memory pool; objects that the simulation still references stay alive (see [below](wv-cleanup)).

Resulting number of wave functions in a run (`initialize_simulation` after `add_wave_vector` of vectors with the listed spins): $[0]\to1$, $[1]\to3$, $[1,1]\to3$ (summed), $[0,1]\to4$, $[1,1,1]\to3$. The seeds of all added vectors are kept, one entry per vector: `[{'spin': 1, 'seed': 0}, {'spin': 1, 'seed': 1}]`.

(wv-constructor)=
## Constructor

`Wave_vector_class(spin=0, polarization_coefficients=None, polarization_phases=None, random_seed=None, independent_fields=False, power_spectrum=None, **wave_function_kwargs)`

| Argument | Type, shape | Meaning, default, validation |
|---|---|---|
| `spin` | `int` or NumPy integer, $\ge0$ | $s$; $2s+1$ components. `TypeError`/`ValueError` otherwise |
| `polarization_coefficients` | `None` or array-like of shape `(2s+1,)`, ordered by $m=-s\dots s$ | real amplitudes $a_m$, normalized by the class so that $\sum a_m^2=1$ (the sign is kept). `None`: drawn uniformly in $[-1,1]$ per component and normalized; in the `independent_fields` mode `None` gives equal amplitudes $1/\sqrt{2s+1}$. `ValueError` for a wrong shape, a non-finite value or a zero vector |
| `polarization_phases` | `None` or array-like of shape `(2s+1,)` | phases $\varphi_m$ in radians. `None`: drawn uniformly in $[0,2\pi)$; zeros in the `independent_fields` mode. `ValueError` for a wrong shape or a non-finite value |
| `random_seed` | `None` or an integer accepted by `numpy.random.default_rng` | seed of the draws above (default path) or of the random fields (`independent_fields`). `None` in the default path uses the global NumPy generator ([seeds](wv-seeds)) |
| `independent_fields` | `bool` | `False`: all components share the profile of the blueprint. `True`: every component gets its own Gaussian random field ([components](wv-components)) |
| `power_spectrum` | `None` or a callable of $\lvert\mathbf k\rvert$ | used only with `independent_fields=True` (ignored otherwise): spectrum of the random fields, flat if `None`. It is called with a NumPy array of $\lvert\mathbf k\rvert=2\pi\,\mathrm{fftfreq}$ values (inverse length units of the run), shape `(N,) * dim`, and must return a real array that can be broadcast to that shape, finite, not negative and positive for at least one wave number; otherwise `ValueError` (see `test_wave_vector_fixes.py`) |
| `**wave_function_kwargs` | | passed to `Wave_function`: `simulation` (required), `packet_type`, `means`, `st_deviations`, `momenta`, `desired_soliton_mass`, `omega` (used by `"LHO"` only) and the ignored `mass`, ... ([Wave function constructor](wf-constructor)) |

(wv-attributes)=
## Attributes

| Attribute | Content |
|---|---|
| `spin`, `random_seed` | as given (`random_seed` is the generated value in the `independent_fields` mode when none was given) |
| `m_values` | `tuple(range(-spin, spin + 1))` |
| `num_components` | $2s+1$ |
| `wave_vector` | list of the $2s+1$ component `Wave_function` objects, ordered by $m$ |
| `wave_blueprint` | the `Wave_function` made from the keywords; its `psi` is the common profile (default path) or provides the mass of the random fields (`independent_fields`) |
| `polarization_coefficients`, `polarization_phases` | the normalized amplitudes $a_m$ and the phases $\varphi_m$ actually used |
| `polarization_bases` | list of the $2s+1$ polarization tensors, shape `(3,) * spin`, `complex128` (for `spin=0` the list holds a 0-d complex array) ([basis](wv-basis)); a lazy property: built on the first read, not used to build the components |
| `index_combinations`, `num_tensor_components`, `index_multiplicities` | the sorted index tuples of a symmetric rank-$s$ tensor in 3 axes (`combinations_with_replacement(range(3), spin)`), their number $\binom{s+2}{2}$ (1, 3, 6, 10 for $s=0\dots3$) and the number of distinct permutations of each (they add up to $3^s$); kept as metadata, not read elsewhere in the library |

(wv-methods)=
## Methods

| Method | Content |
|---|---|
| `spin_one_basis()` (static) | dictionary $m\to$ vector in $\mathbb C^3$ for $s=1$ |
| `generate_spin_basis(spin)` (class method) | list of the $2s+1$ tensors, ordered by $m$ ([basis](wv-basis)) |
| `_create_polarization_wave_functions()` | the default components (returns a list of `Wave_function`) |
| `_create_independent_wave_functions(rng, power_spectrum)` | the components of the `independent_fields` mode |
| `cleanup_wave_vector()` | free the vector, see below |
| `get_index_multiplicities(index_combinations)` (module function) | dictionary index tuple $\to$ number of distinct permutations (the multinomial coefficient) |

(wv-cleanup)=
### `cleanup_wave_vector`

Calls `wave_vector.clear()` on the list, sets `wave_blueprint`, `polarization_bases` (it then stays `None`, it is not rebuilt), `polarization_coefficients` and `polarization_phases` to `None`, runs `gc.collect()` and `cp.get_default_memory_pool().free_all_blocks()` (skips the memory-pool call if CuPy is unavailable). `spin` and `random_seed` stay. The simulation keeps its own copy of the list (`add_wave_vector` stores `wave_vector[:]`), so the components inside
`sim.wave_vectors` or `sim.wave_functions` survive a cleanup of the vector that was added.

```{toctree}
:hidden:

spin_basis
performance_and_validation
```

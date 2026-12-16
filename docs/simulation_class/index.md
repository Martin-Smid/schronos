(sim-class)=
# Simulation class

`Simulation_Class` (`schronos/Classes/Simulation_Class.py`) configures the computational domain, the grid, physical units, time
integration and the enabled physics. It owns every other component: ULDM wave functions, baryonic particles, gas, sinks, the propagator
and the evolution engine (which in turn owns output and diagnostics).

See also: [User guide](../user_guide.md) (workflow), [API reference](../api.md) (autodoc), [Sink formation](../sink_formation.md),
[Evolution](../evolution_class/index.md).

See [Validation](validation.md) for the repository tests covering simulation setup and restart.

## Simulation lifecycle

1. **Construct.** Spatial and Fourier grids, units and the (optional) sponge are created immediately, on the GPU.
2. **Attach components.** Add the wave vectors, baryonic systems and the optional external density right after constructing the simulation, and set any additional switches (see [Configuration](configuration.md)) before `evolve()`: the automatic sink thresholds are resolved during initialization.
3. **`evolve()`.** Calls `initialize_simulation()` (collect wave functions, build propagator and evolution engine, check the time step,
   resolve sink thresholds), integrates and writes output.
4. **Inspect** the returned wave functions and the output folder. Continue with `resume()` (interrupted run) or `start_new_segment()`
   (finished run); see [Restart and continuation](sim-restart).

`evolve()` calls `initialize_simulation()` only when it is needed: when no evolution exists yet or the previous run on this object has
finished. After an explicit `initialize_simulation()`, `evolve()` uses the objects that call built, so changes you made on `sim.evolution`
(for example `scribe.output_root`) take effect. A second `evolve()` builds a new propagator, evolution engine and run folder; see
[`initialize_simulation()`](sim-initialize).

Start with the [wave-only run](../user_guide.md#run-a-small-soliton) in the user guide. See [Restart examples](sim-recipes) for adding a sink after relaxation.

## Contents

```{toctree}
:maxdepth: 2

configuration
physics
api
restart_and_recipes
validation
```

| Page | Contents |
|---|---|
| [Configuration](configuration.md) | constructor, units, switches, grid memory, time-step restriction |
| [Physical models](physics.md) | static potential, sponge, self-interaction, sinks, legacy `baryonic_model` |
| [Public API](api.md) | methods and state / output attributes |
| [Restart examples](restart_and_recipes.md) | adding a sink at a completed endpoint |
| [Validation](validation.md) | repository tests for setup and restart |

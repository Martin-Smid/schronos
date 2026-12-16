# Overview

SCHRONOS evolves scalar or spinor wave fields on one-, two-, or three-dimensional grids. It uses FFTs for spectral propagation and the Poisson gravity solve. Runs can include [self-interaction](self_interaction.md), collisionless particles, finite-volume gas, or sink particles. Component support varies by [dimension](dimensions.md) and [run mode](run_modes.md). With gravity and physical units disabled, the wave solver can model harmonic oscillators and paraxial optics.

| I want to ... | Go to |
|---|---|
| install and run a first simulation | [Installation](installation.md), [User guide](user_guide.md) |
| know what works in 1D, 2D, 3D | [Supported dimensions](dimensions.md) |
| solve a plain Schrödinger / optics problem | [Units-free mode](units_free_mode.md) |
| add self-interaction | [Self-interaction](self_interaction.md) |
| see how the code was checked | [Validation and tests](validation/index.md), [Test catalogue](tests_catalog.md) |

## Solver classes

| Area | Class guides |
|---|---|
| Setup and time stepping | [Simulation](simulation_class/index.md), [Evolution](evolution_class/index.md), [Propagator](propagator_class/index.md) |
| Wave fields and initial conditions | [Wave function](wave_function_class/index.md), [Wave packet](wave_packet_class/index.md), [Wave vector](wave_vector_class/index.md) |
| Baryonic components | [Collisionless particles](nbody_particles_class/index.md), [Gas](fluid_class/index.md), [Sink particles](sink_nbody_class/index.md) |
| Diagnostics and output | [Diagnostics](diagnostics_class/index.md), [Scribe](scribe_class/index.md) |

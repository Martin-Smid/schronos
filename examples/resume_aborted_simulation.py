"""Resume an aborted simulation from its latest complete checkpoint."""

if __package__:
    from ._runtime import configure_cuda_on_windows
else:
    from _runtime import configure_cuda_on_windows

configure_cuda_on_windows()

from schronos.Classes.Simulation_Class import Simulation_Class


simulation_directory = "schronos_output/simulation_..."

sim = Simulation_Class.from_checkpoint(simulation_directory)

# resume() calls evolve() internally; no second evolve() call is needed.
sim.resume(save_every=50)

"""SCHRONOS: GPU framework for coupled Schroedinger-Poisson, N-body, hydrodynamic and sink simulations.

``import schronos`` works without CuPy (version and metadata only). The solver classes below are loaded on first use
and need CuPy matching the installed CUDA toolkit, for example ``pip install "schronos[cuda12]"``.
"""
from importlib import import_module

__version__ = "0.1.0"

_EXPORTS = {
    "Simulation_Class": "schronos.Classes.Simulation_Class",
    "Wave_vector_class": "schronos.Classes.Wave_vector_class",
    "Fluid": "schronos.Classes.Nbody_classes.Fluid",
    "SinkNBody": "schronos.Classes.Nbody_classes.Sink_N_Body",
    "Baryons": "schronos.Classes.Nbody_classes.Baryonic_N_body",
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'schronos' has no attribute {name!r}")
    try:
        value = getattr(import_module(_EXPORTS[name]), name)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] == "cupy":
            raise ImportError(
                "SCHRONOS solvers need CuPy and an NVIDIA GPU. Install the CuPy build for your CUDA version, e.g. "
                "pip install 'schronos[cuda12]' (or use the CuPy of your cluster module)."
            ) from error
        raise
    globals()[name] = value
    return value

"""Check: self-interaction is off unless the user asks for it (see docs/self_interaction.md)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schronos.Classes.Simulation_Class import Simulation_Class


def main():
    kwargs = dict(dim=3, boundaries=[(-5, 5)] * 3, N=16, total_time=0.01, h=1e-4, use_units=True, use_sponge=False)
    assert Simulation_Class(**kwargs).use_self_int is False, "self_int must be off by default"
    assert Simulation_Class(**kwargs).self_int_model == 0, "self_int_model must be 0 by default"
    assert Simulation_Class(self_int_model="kerr", self_int_g=0.1, **kwargs).use_self_int is True, "a model must switch it on"
    print("PASS: self-interaction is off by default and can be switched on by self_int_model")


if __name__ == "__main__":
    main()

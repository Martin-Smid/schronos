"""Plot normalized maximum-density histories."""


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plots.plot_max_values import main, plot_max_values


if __name__ == "__main__":
    main()

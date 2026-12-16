"""Sphinx configuration. Build locally: sphinx-build -b html docs docs/_build/html"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

project = "SCHRONOS"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.extlinks",
]

# Links to files outside docs/ (tests, examples): {gh}`tests/run_all.py`. Point it at the branch the site is built from.
extlinks = {"gh": ("https://github.com/Martin-Smid/schronos/blob/main/%s", "%s")}
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 4          # lets [text](#heading-slug) links resolve inside a page

# The API reference must build without a GPU: CuPy is replaced by a mock.
autodoc_mock_imports = ["cupy", "cupyx"]
autodoc_member_order = "bysource"

html_theme = "furo"
html_copy_source = False          # do not publish the page sources (_sources/*.txt)

# Private working files (git-ignored) and build output must never enter the site, also when they are present in a local checkout.
exclude_patterns = [
    "_build",
    "t5",
    "clanek_BC_obsah.md",
    "paper1_outline.tex",
    "paperBC_draft.tex",
]

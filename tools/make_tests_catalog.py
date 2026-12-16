"""Build docs/tests_catalog.md from the docstrings of tests/**/*.py (static parse: no import of the tests, no GPU, standard library only).

Usage (from the repository root):  python tools/make_tests_catalog.py [--out docs/tests_catalog.md]

Use registered labels and standalone docstrings. Each file links to the full test and its references.
"""
import argparse
import ast
import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Martin-Smid/schronos/blob/main"   # the branch the site is built from
SKIP_DIRS = {"results", "__pycache__", "resources"}
TITLE_RE = re.compile(r"^(?:physics validation|test|check|optics test \d+(?: \(Kerr\))?|validation)\s*[:.-]\s*", re.I)
# private material and local paths must never reach the public site
PRIVATE_RE = re.compile(r"(?!x)x")   # nothing to hide in the public tree
LOCAL_PATH_RE = re.compile(r"(?:[A-Za-z]:[/\\]|~/)[^\s,;)]*")
SECTIONS = [("ULDM", "ULDM solver, solitons, self-interaction"), ("ULDM/optics", "Paraxial optics and lasers"),
            ("gas", "Gas hydrodynamics (Fluid)"), ("particle", "N-body particles"), ("sink", "Sink particles"),
            ("other", "Infrastructure, diagnostics, restart, time step"), ("spin", "Spin and multi-component fields")]


NOTES = {
    "ULDM/test_isolated_gravity_dynamics.py": (
        "Isolated soliton density, energy and phase against the stationary solution and a larger periodic box. "
        "Two-soliton acceleration against Newtonian gravity."
    ),
    "ULDM/optics/test_optics_fresnel_slit.py": (
        "Slit diffraction against Fresnel integrals (Born & Wolf, Principles of Optics, sec. 8.7 and "
        "Goodman, Introduction to Fourier Optics, sec. 4.5)."
    ),
}


def summary(path):
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    first = re.split(r"\n\s*\n", doc.strip(), maxsplit=1)[0]
    title = TITLE_RE.sub("", " ".join(first.split())) or path.stem.replace("_", " ")
    return re.sub(r" \((?:A4|A5|B1|B2)\)(?=\.?$)", "", title)


def esc(s):
    s = PRIVATE_RE.sub("", s)
    s = LOCAL_PATH_RE.sub("", s)
    s = s.replace("`", "")
    s = s.replace("|", "\\|").replace("*", "\\*").replace("$", "\\$").replace("<", "&lt;").replace("[", "\\[").replace("]", "\\]")
    s = " ".join(s.split())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "tests_catalog.md"))
    a = ap.parse_args()
    checks = runpy.run_path(str(ROOT / "tests" / "run_all.py"))["CHECKS"]
    suites = {path: suite for suite, path, _ in checks}
    labels = {path: label for _, path, label in checks}
    files = [p for p in sorted((ROOT / "tests").rglob("*.py")) if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)]
    body, total = [], 0
    for sub, title in SECTIONS:
        rows = []
        for p in files:
            rel = p.relative_to(ROOT / "tests").as_posix()
            d = rel.rsplit("/", 1)[0] if "/" in rel else "."
            if d != sub or not (p.name.startswith("test_") or d == "spin"):
                continue
            what = NOTES.get(rel) or labels.get(rel) or summary(p)
            rows.append(f"| [`{rel}`]({REPO_URL}/tests/{rel}) | {esc(what)} | {suites.get(rel, 'standalone')} "
                        f"| `python tests/{rel}` |")
        if rows:
            total += len(rows)
            body += [f"## {title}", "", "| test | what it checks | suite | run alone |",
                     "|---|---|---|---|", *rows, ""]
    head = ["# Test catalogue", "",
            "Follow a file link for the full setup, reference solution and tolerances. "
            "Run individual scripts from the repository root. "
            "The regression and validation suites both run with `python tests/run_all.py`. "
            "Standalone scripts run individually. "
            f"{total} scripts listed, including the spin measurement scripts: {len(checks)} registered in `tests/run_all.py` "
            f"({sum(s == 'regression' for s in suites.values())} regression, {sum(s == 'validation' for s in suites.values())} validation) "
            f"and {len(list((ROOT / 'tests' / 'spin').glob('test_*.py')))} spin tests that run individually. "
            "See the [tests README](https://github.com/Martin-Smid/schronos/blob/main/tests/README.md) for performance benchmarks and profiling commands.", ""]
    Path(a.out).write_text("\n".join(head + body) + "\n", encoding="utf-8")
    print(f"{total} tests -> {a.out}")


if __name__ == "__main__":
    main()

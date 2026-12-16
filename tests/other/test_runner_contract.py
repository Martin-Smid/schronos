"""Failure paths for the validation runner, without a GPU."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all


def main():
    case = unittest.TestCase()
    path = "other/test_gravity_couplings.py"
    case.assertIn(path, run_all.REQUIRED)
    run_all.run_case(path, lambda: True)
    for result in (None, False, "SKIP", "INCONCLUSIVE", "BENCHMARK"):
        with case.assertRaises(RuntimeError):
            run_all.run_case(path, lambda: result)
    with case.assertRaises(RuntimeError):
        run_all.run_case(run_all.ADAPTIVE, lambda key: None, "wave")

    def broken():
        raise ValueError("supported branch failed")

    with case.assertRaisesRegex(ValueError, "supported branch failed"):
        run_all.run_case("sink/test_sink_force_balance.py", broken)
    with patch.object(run_all, "CHECKS", ()), patch.object(sys, "argv", ["run_all.py"]):
        with case.assertRaises(SystemExit) as failure:
            run_all.main()
        case.assertNotEqual(failure.exception.code, 0)
    result = subprocess.run([sys.executable, "-O", run_all.__file__],
                            capture_output=True, text=True, timeout=15)
    case.assertNotEqual(result.returncode, 0)
    case.assertIn("require assertions", result.stderr)
    print("PASS: missing evidence, unsupported status, raised exception and -O rejected")


if __name__ == "__main__":
    main()

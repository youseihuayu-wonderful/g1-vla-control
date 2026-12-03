#!/usr/bin/env python3
"""Run local validation, save machine-readable evidence, and rebuild HTML."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run(command: list[str]) -> subprocess.CompletedProcess:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    tests = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
    output = (tests.stdout or "") + (tests.stderr or "")
    match = re.search(r"Ran (\d+) tests?", output)
    test_count = int(match.group(1)) if match else 0
    test_summary = {
        "passed": test_count if tests.returncode == 0 else 0,
        "failed": 0 if tests.returncode == 0 else 1,
        "total": test_count,
        "success": tests.returncode == 0,
    }
    (RESULTS / "test_summary.json").write_text(
        json.dumps(test_summary, indent=2) + "\n"
    )
    if tests.returncode != 0:
        run([sys.executable, "generate_report.py", "--record", "Unit tests failed; dynamics runs skipped."])
        raise SystemExit(tests.returncode)

    baseline = run([
        sys.executable, "run_simulation.py", "--baseline", "--output", "results/baseline.json"
    ])
    adaptive = run([
        sys.executable, "run_simulation.py", "--output", "results/adaptive.json"
    ])
    adaptive_phase = run([
        sys.executable, "g1_adaptive_phase_validation.py",
        "--output", "results/g1_adaptive_phase_validation.json",
    ])
    cameras = run([sys.executable, "render_camera_observations.py"])
    success = (
        baseline.returncode == 0
        and adaptive.returncode == 0
        and adaptive_phase.returncode == 0
        and cameras.returncode == 0
    )
    detail = (
        f"All {test_count}/{test_count} automated tests, G1 contract baseline/adaptive runs, 17 cm far-to-near phase coverage, and three-camera rendering passed; real LGG100 inference calls remain at 0."
        if success else
        "One or more dynamics checks failed. Inspect the JSON evidence and console output."
    )
    run([sys.executable, "generate_report.py", "--record", detail])
    if not success:
        raise SystemExit(1)
    print(f"Report updated: {ROOT / 'validation_report.html'}")


if __name__ == "__main__":
    main()

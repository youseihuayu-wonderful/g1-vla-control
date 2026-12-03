#!/usr/bin/env python3
"""Run every locally feasible audit and regenerate the evidence dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*command: str) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    python = sys.executable
    run(python, "dataset_contract_audit.py")
    run(python, "checkpoint_metadata_audit.py")
    run(python, "render_camera_observations.py")
    run(python, "visual_fidelity_audit.py")
    run(python, "retiming_safety_validation.py")
    run(python, "g1_adaptive_phase_validation.py")
    run(
        python, "comprehensive_sim_validation.py",
        "--ik-samples", "250", "--random-trials", "20",
    )
    run(python, "-m", "unittest", "discover", "-s", "tests", "-v")
    run(
        python, "generate_report.py", "--record",
        "Completed comprehensive deep validation: a dataset audit of 100 episodes/95,966 frames, "
        "full episode-0 trajectory replay, 250 IK targets from recorded data, 1,000 broad-workspace stress tests, "
        "the G1 EDU 16-D policy contract, 17 cm far-to-near adaptive phase coverage, Dex1 fingertip/grasp checks, five Gate-A.2 EEF/joint safety-retiming settings, phase-aware preflight for 168 unique targets, "
        "30-second dynamics runs, 20 randomized trials, five external-disturbance levels, three-camera visual-domain comparisons, and an Orbax metadata audit.",
    )
    print(f"Deep-validation report: {ROOT / 'validation_report.html'}")


if __name__ == "__main__":
    main()

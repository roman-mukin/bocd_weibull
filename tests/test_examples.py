"""Smoke checks for the published quick start and runnable tutorials."""

import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script", "output"),
    [
        ("mean_shift.py", "[50]"),
        ("poisson_counts.py", "sample 45"),
        ("fit_hazard.py", "standard error"),
        ("forecast.py", "P(change within 15 steps)"),
    ],
)
def test_tutorial_runs(script: str, output: str, tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-I", str(_PROJECT / "examples" / script)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output in run.stdout


def test_quick_start_runs(tmp_path: Path) -> None:
    home = (_PROJECT / "docs" / "index.md").read_text(encoding="utf-8")
    source = home.split("```python\n", 1)[1].split("```", 1)[0]
    run = subprocess.run(
        [sys.executable, "-I", "-c", source],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Boundary before sample 50" in run.stdout
    assert "P(change within 10 steps)" in run.stdout

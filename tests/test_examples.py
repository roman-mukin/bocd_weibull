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
        ("fit_hazard.py", "95% interval"),
        ("forecast.py", "P(change within 15 steps)"),
        ("run_length_animation.py", "Estimated segment starts [57, 88, 129, 169]"),
        ("demo_animation.py", "BOCD, Weibull hazard: alarm at age"),
        (
            "moving_average_animation.py",
            "moving average of 10 samples 0.53, BOCD 0.43 (noise sd)",
        ),
        ("aging_device.py", "Log evidence: device clock"),
        ("slow_degradation.py", "passes 0.99 at sample 491"),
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


@pytest.mark.parametrize(
    ("script", "options"),
    [
        ("demo_animation.py", []),
        ("run_length_animation.py", []),
        ("moving_average_animation.py", ["--runs", "3"]),
    ],
)
def test_demo_renders_summary_and_animation(
    script: str, options: list[str], tmp_path: Path
) -> None:
    pytest.importorskip("matplotlib")
    png, gif = tmp_path / "demo.png", tmp_path / "demo.gif"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(_PROJECT / "examples" / script),
            "--png",
            str(png),
            "--gif",
            str(gif),
            "--stride",
            "80",
            "--fps",
            "1",
            *options,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    assert png.read_bytes().startswith(b"\x89PNG")
    assert gif.read_bytes().startswith(b"GIF8")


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
    assert "Change detected at sample 50; segment starts at sample 50" in run.stdout
    assert "P(change within 10 steps)" in run.stdout


def test_readme_example_runs(tmp_path: Path) -> None:
    readme = (_PROJECT / "README.md").read_text(encoding="utf-8")
    source = readme.split("```python\n", 1)[1].split("```", 1)[0]
    run = subprocess.run(
        [sys.executable, "-I", "-c", source],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Degradation detected at age 2137" in run.stdout


def test_slow_degradation_study_and_figure(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    figure = tmp_path / "slow.png"
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_PROJECT / "examples" / "slow_degradation.py"),
            "--runs",
            "2",
            "--output",
            str(figure),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "start dated late by" in run.stdout
    rows = [line for line in run.stdout.splitlines() if " | " in line]
    assert len(rows) == 6  # A header and one row per drift rate.
    assert figure.read_bytes().startswith(b"\x89PNG")

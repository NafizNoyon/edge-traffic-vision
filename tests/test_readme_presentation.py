import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"


def read_readme() -> str:
    return README.read_text(encoding="utf-8")


def test_readme_has_professional_landing_header() -> None:
    text = read_readme()

    assert "# Edge Traffic Vision" in text
    assert "actions/workflows/ci.yml/badge.svg" in text
    assert "Python-3.12" in text
    assert "License-MIT" in text
    assert "Stage-Engineering%20Preview" in text


def test_readme_contains_architecture_and_results() -> None:
    text = read_readme()

    assert "## Verified Results" in text
    assert "## System Architecture" in text
    assert "```mermaid" in text
    assert "flowchart LR" in text

    for metric in (
        "2,500 images",
        "45,443",
        "0.14127",
        "0.07561",
        "3.317x",
        "39.71%",
        "70.09 FPS",
        "43.24 FPS",
        "21.77 FPS",
    ):
        assert metric in text


def test_readme_documents_quick_start_and_all_clis() -> None:
    text = read_readme()

    assert "## Quick Start" in text
    assert "## Command Reference" in text
    assert "python -m pip install --no-deps -e ." in text

    commands = {
        "edge-traffic-ingest",
        "edge-traffic-dataset-check",
        "edge-traffic-train",
        "edge-traffic-baseline",
        "edge-traffic-benchmark",
        "edge-traffic-export-onnx",
        "edge-traffic-backend-benchmark",
        "edge-traffic-robustness",
        "edge-traffic-video",
    }

    for command in commands:
        assert f"`{command}`" in text


def test_readme_preserves_conservative_release_language() -> None:
    text = read_readme()
    normalized = " ".join(text.split())

    assert "## Release Status" in text
    assert "Package metadata version: `0.1.0`" in text
    assert "Repository license: MIT" in text
    assert "MIT licensing completed" in text
    assert "Continuous road-video validation" in text
    assert "not published" in text
    assert "not bundled" in text
    assert "must not be described as production-ready" in normalized


def test_readme_relative_markdown_links_resolve() -> None:
    text = read_readme()

    targets = re.findall(
        r"\[[^\]]+\]\(([^)]+\.md)\)",
        text,
    )

    assert targets

    missing = [
        target
        for target in targets
        if not (PROJECT_ROOT / target).is_file()
    ]

    assert missing == []

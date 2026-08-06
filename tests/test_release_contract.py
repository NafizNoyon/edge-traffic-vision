import ast
import runpy
import tomllib
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = PROJECT_ROOT / "pyproject.toml"
PACKAGE_INIT = (
    PROJECT_ROOT
    / "src"
    / "edge_traffic_vision"
    / "__init__.py"
)
README = PROJECT_ROOT / "README.md"
CHANGELOG = PROJECT_ROOT / "CHANGELOG.md"
RELEASE_NOTES = (
    PROJECT_ROOT
    / "docs"
    / "releases"
    / "v0.1.0.md"
)
RELEASE_CHECKLIST = (
    PROJECT_ROOT
    / "docs"
    / "release_checklist.md"
)
RELEASE_WORKFLOW = (
    PROJECT_ROOT
    / ".github"
    / "workflows"
    / "release.yml"
)
CI_WORKFLOW = (
    PROJECT_ROOT
    / ".github"
    / "workflows"
    / "ci.yml"
)
RELEASE_VALIDATOR = (
    PROJECT_ROOT
    / "scripts"
    / "verify_release_artifacts.py"
)


def load_metadata() -> dict:
    return tomllib.loads(
        PYPROJECT.read_text(encoding="utf-8")
    )


def load_workflow(path: Path) -> dict:
    return yaml.safe_load(
        path.read_text(encoding="utf-8")
    )


def workflow_trigger(workflow: dict) -> dict:
    trigger = workflow.get("on")

    if trigger is None:
        trigger = workflow.get(True)

    assert isinstance(trigger, dict)
    return trigger


def commands_for(job: dict) -> str:
    return "\n".join(
        str(step.get("run", ""))
        for step in job["steps"]
    )


def actions_for(job: dict) -> set[str]:
    return {
        str(step.get("uses", ""))
        for step in job["steps"]
        if "uses" in step
    }


def step_named(job: dict, name: str) -> dict:
    matches = [
        step
        for step in job["steps"]
        if step.get("name") == name
    ]

    assert len(matches) == 1
    return matches[0]


def test_release_metadata_contract() -> None:
    project = load_metadata()["project"]

    assert project["version"] == "0.1.0"
    assert (
        "Development Status :: 3 - Alpha"
        in project["classifiers"]
    )
    assert project["urls"]["Repository"].endswith(
        "NafizNoyon/edge-traffic-vision"
    )
    assert project["urls"]["Issues"].endswith("/issues")


def test_source_version_matches_project_metadata() -> None:
    module = ast.parse(
        PACKAGE_INIT.read_text(encoding="utf-8")
    )

    version_assignments = [
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "__version__"
            for target in node.targets
        )
    ]

    assert len(version_assignments) == 1

    source_version = ast.literal_eval(
        version_assignments[0].value
    )

    assert source_version == "0.1.0"
    assert source_version == load_metadata()["project"]["version"]


def test_changelog_keeps_release_content_unreleased() -> None:
    text = CHANGELOG.read_text(encoding="utf-8")

    assert "## [Unreleased]" in text
    assert "## [0.1.0] -" not in text
    assert (
        "Convert this section to a dated 0.1.0 entry"
        in text
    )
    assert "Continuous road-video validation" in text
    assert "MIT License and SPDX package metadata" in text
    assert "Tag-only release workflow" in text
    assert "3.317x" in text


def test_release_notes_and_checklist_are_conservative() -> None:
    notes = RELEASE_NOTES.read_text(encoding="utf-8")
    checklist = RELEASE_CHECKLIST.read_text(encoding="utf-8")

    normalized_notes = " ".join(notes.split())

    assert "engineering-preview" in notes
    assert (
        "must not be described as production-ready"
        in normalized_notes
    )
    assert "does not bundle" in notes
    assert (
        "continuous road-video validation"
        in notes.lower()
    )

    assert "- [x] Select and add the MIT License" in checklist
    assert "## Changelog finalization" in checklist
    assert "Do not insert the final release date" in checklist
    assert "Package preflight job passes" in checklist
    assert "--prerelease" in checklist
    assert "git tag -a v0.1.0" in checklist
    assert "gh release create v0.1.0" in checklist


def test_release_workflow_is_tag_only_and_non_publishing() -> None:
    workflow = load_workflow(RELEASE_WORKFLOW)
    trigger = workflow_trigger(workflow)
    package_job = workflow["jobs"]["package"]

    commands = commands_for(package_job)
    actions = actions_for(package_job)
    checkout = step_named(
        package_job,
        "Checkout tagged commit",
    )

    assert trigger["push"]["tags"] == ["v*.*.*"]
    assert "workflow_dispatch" not in trigger
    assert checkout["with"]["fetch-depth"] == 0
    assert package_job["runs-on"] == "ubuntu-latest"
    assert workflow["permissions"]["contents"] == "read"

    assert "refs/tags/" in commands
    assert "git rev-parse HEAD" in commands
    assert "verify_release_artifacts.py" in commands
    assert "--expected-tag" in commands
    assert "python -m build" in commands
    assert "python -m twine check dist/*" in commands
    assert ".release-venv/bin/python" in commands
    assert "Installed version" in commands
    assert "actions/upload-artifact@v4" in actions

    assert "exec(" not in commands
    assert "pypi" not in commands.lower()
    assert "gh release create" not in commands


def test_ci_runs_package_preflight() -> None:
    workflow = load_workflow(CI_WORKFLOW)
    package_job = workflow["jobs"]["package"]

    commands = commands_for(package_job)

    assert package_job["name"] == "Package preflight"
    assert package_job["needs"] == "quality"
    assert package_job["runs-on"] == "ubuntu-latest"

    assert "verify_release_artifacts.py" in commands
    assert "python -m build" in commands
    assert "python -m twine check dist/*" in commands
    assert "--dist-dir dist" in commands
    assert ".package-venv/bin/python" in commands
    assert "Installed version" in commands


def test_release_validator_checks_artifact_contract() -> None:
    text = RELEASE_VALIDATOR.read_text(encoding="utf-8")

    assert "License-Expression" in text
    assert "License-File" in text
    assert "FORBIDDEN_ARTIFACT_SUFFIXES" in text
    assert '".onnx"' in text
    assert '".pt"' in text
    assert '".mp4"' in text
    assert "zipfile.ZipFile" in text
    assert "tarfile.open" in text
    assert "exec(" not in text


def test_release_validator_normalizes_platform_line_endings() -> None:
    namespace = runpy.run_path(str(RELEASE_VALIDATOR))
    normalize = namespace["normalize_line_endings"]

    assert (
        normalize("MIT License\r\nLine two\rLine three\n")
        == "MIT License\nLine two\nLine three\n"
    )


def test_readme_exposes_release_status_and_blockers() -> None:
    text = README.read_text(encoding="utf-8")

    assert "## Release Status" in text
    assert "Package metadata version: `0.1.0`" in text
    assert "Continuous road-video validation" in text
    assert "Repository license: MIT" in text
    assert "MIT licensing completed" in text

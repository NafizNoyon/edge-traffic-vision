import ast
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


def load_metadata() -> dict:
    return tomllib.loads(
        PYPROJECT.read_text(encoding="utf-8")
    )


def load_workflow() -> dict:
    return yaml.safe_load(
        RELEASE_WORKFLOW.read_text(encoding="utf-8")
    )


def workflow_trigger(workflow: dict) -> dict:
    trigger = workflow.get("on")

    if trigger is None:
        trigger = workflow.get(True)

    assert isinstance(trigger, dict)
    return trigger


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


def test_changelog_contains_release_and_pending_work() -> None:
    text = CHANGELOG.read_text(encoding="utf-8")

    assert "## [Unreleased]" in text
    assert "## [0.1.0] - 2026-08-06" in text
    assert "Continuous road-video validation" in text
    assert "MIT License and SPDX package metadata" in text
    assert "Repository license selection and addition" not in text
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
    assert "continuous road-video validation" in notes.lower()

    assert "- [x] Select and add the MIT License" in checklist
    assert "--prerelease" in checklist
    assert "git tag -a v0.1.0" in checklist
    assert "gh release create v0.1.0" in checklist


def test_release_workflow_builds_without_publishing() -> None:
    workflow = load_workflow()
    trigger = workflow_trigger(workflow)
    package_job = workflow["jobs"]["package"]

    commands = "\n".join(
        str(step.get("run", ""))
        for step in package_job["steps"]
    )

    actions = {
        str(step.get("uses", ""))
        for step in package_job["steps"]
        if "uses" in step
    }

    assert trigger["push"]["tags"] == ["v*.*.*"]
    assert package_job["runs-on"] == "ubuntu-latest"
    assert workflow["permissions"]["contents"] == "read"

    assert "python -m build" in commands
    assert "python -m twine check dist/*" in commands
    assert "Tag mismatch" in commands
    assert "Installed version" in commands
    assert "ast.literal_eval" in commands
    assert "actions/upload-artifact@v4" in actions

    assert "exec(" not in commands
    assert "pypi" not in commands.lower()
    assert "gh release create" not in commands


def test_readme_exposes_release_status_and_blockers() -> None:
    text = README.read_text(encoding="utf-8")

    assert "## Release Status" in text
    assert "Package metadata version: `0.1.0`" in text
    assert "Continuous road-video validation" in text
    assert "Repository license: MIT" in text
    assert "MIT licensing completed" in text

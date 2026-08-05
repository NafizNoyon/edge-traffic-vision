from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
DOCUMENTATION = PROJECT_ROOT / "docs" / "docker.md"


def test_dockerfile_uses_non_root_cpu_runtime() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert text.startswith("FROM python:3.12-slim-bookworm\n")
    assert "USER appuser" in text
    assert 'ENTRYPOINT ["edge-traffic-video"]' in text
    assert 'CMD ["--help"]' in text
    assert "COPY .\n" not in text
    assert "COPY models" not in text
    assert "COPY data" not in text


def test_dockerfile_creates_mount_directories() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    for path in (
        "/app/input",
        "/app/models/onnx",
        "/app/reports/video_inference",
        "/app/reports/metrics/video_inference",
    ):
        assert path in text

    assert text.index("USER appuser") < text.index("ENTRYPOINT")


def test_dockerignore_excludes_sensitive_artifacts() -> None:
    entries = {
        line.strip()
        for line in DOCKERIGNORE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    }

    required = {
        ".git",
        ".venv",
        ".env",
        "data",
        "models",
        "reports",
        "*.pt",
        "*.onnx",
        "*.engine",
    }

    assert required <= entries


def test_ci_contains_docker_build_and_smoke_checks() -> None:
    workflow = yaml.safe_load(
        WORKFLOW.read_text(encoding="utf-8")
    )
    docker_job = workflow["jobs"]["docker"]
    commands = "\n".join(
        str(step.get("run", ""))
        for step in docker_job["steps"]
    )

    assert docker_job["needs"] == "quality"
    assert "docker build" in commands
    assert (
        "docker run --rm edge-traffic-vision:ci --help"
        in commands
    )
    assert "id -u" in commands
    assert (
        "touch /app/reports/video_inference/.write-test"
        in commands
    )
    assert "docker image inspect" in commands


def test_docker_documentation_requires_external_mounts() -> None:
    text = DOCUMENTATION.read_text(encoding="utf-8")

    assert "/app/models/onnx" in text
    assert "/app/input" in text
    assert "/app/reports" in text
    assert "does not bundle datasets" in text
    assert "--preflight-only" in text
    assert "non-root" in text
    assert "CPU-only" in text

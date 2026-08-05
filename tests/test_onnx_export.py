from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

from edge_traffic_vision.optimization import onnx_export


def write_config(
    path: Path,
    weights: Path,
    output_directory: Path,
    **overrides: object,
) -> Path:
    """Write a complete test ONNX export configuration."""
    config: dict[str, object] = {
        "model": {
            "weights": str(weights),
            "task": "detect",
        },
        "export": {
            "image_size": 320,
            "batch_size": 1,
            "dynamic": False,
            "simplify": False,
            "opset": 17,
            "device": "cpu",
        },
        "output": {
            "directory": str(output_directory),
            "onnx_filename": "model.onnx",
            "manifest_filename": "manifest.json",
            "overwrite": False,
        },
    }

    for key, value in overrides.items():
        section_name, field_name = key.split("__", maxsplit=1)
        section = config[section_name]

        if not isinstance(section, dict):
            raise TypeError("Test configuration section is invalid.")

        section[field_name] = value

    path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return path


class FakeYOLO:
    """Create a deterministic fake ONNX artifact."""

    calls: ClassVar[list[dict[str, object]]] = []

    def __init__(self, weights: str, task: str) -> None:
        self.weights = Path(weights)
        self.task = task

    def export(self, **arguments: object) -> str:
        type(self).calls.append(arguments)
        output = self.weights.with_suffix(".onnx")
        output.write_bytes(b"fake-onnx-artifact")
        return str(output)


@pytest.fixture
def fake_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace heavyweight model export and graph inspection."""
    FakeYOLO.calls.clear()
    monkeypatch.setattr(onnx_export, "YOLO", FakeYOLO)
    monkeypatch.setattr(
        onnx_export,
        "inspect_onnx_model",
        lambda path: {
            "checker_passed": True,
            "providers": ["CPUExecutionProvider"],
            "inputs": [
                {
                    "name": "images",
                    "element_type": "FLOAT",
                    "shape": [1, 3, 320, 320],
                }
            ],
            "outputs": [
                {
                    "name": "output0",
                    "element_type": "FLOAT",
                    "shape": [1, 14, 2100],
                }
            ],
        },
    )


def test_parse_arguments_uses_default_config() -> None:
    args = onnx_export.parse_arguments([])
    assert args.config == onnx_export.DEFAULT_CONFIG_PATH


def test_load_config_requires_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- item\n", encoding="utf-8")

    with pytest.raises(TypeError, match="must be a mapping"):
        onnx_export.load_config(config_path)


def test_file_sha256_returns_expected_digest(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"edge-traffic")

    assert onnx_export.file_sha256(source) == hashlib.sha256(
        b"edge-traffic"
    ).hexdigest()


def test_export_rejects_non_detect_task(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        tmp_path / "output",
        model__task="classify",
    )

    with pytest.raises(ValueError, match="detect"):
        onnx_export.export_onnx(config)


def test_export_requires_existing_checkpoint(tmp_path: Path) -> None:
    config = write_config(
        tmp_path / "config.yaml",
        tmp_path / "missing.pt",
        tmp_path / "output",
    )

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        onnx_export.export_onnx(config)


def test_export_rejects_non_boolean_dynamic(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        tmp_path / "output",
        export__dynamic="false",
    )

    with pytest.raises(TypeError, match="must be boolean"):
        onnx_export.export_onnx(config)


def test_export_rejects_invalid_onnx_filename(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        tmp_path / "output",
        output__onnx_filename="model.pt",
    )

    with pytest.raises(ValueError, match=r"\.onnx"):
        onnx_export.export_onnx(config)


def test_export_refuses_existing_output(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    output = tmp_path / "output"
    output.mkdir()
    (output / "model.onnx").write_bytes(b"existing")
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        output,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        onnx_export.export_onnx(config)


def test_export_writes_artifact_and_manifest(
    tmp_path: Path,
    fake_export: None,
) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"selected-weights")
    output = tmp_path / "output"
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        output,
    )

    result = onnx_export.export_onnx(config)

    assert result.onnx_path.read_bytes() == b"fake-onnx-artifact"
    assert result.manifest_path.is_file()
    assert result.manifest["validation"]["checker_passed"] is True
    assert result.manifest["export"]["opset"] == 17
    assert result.manifest["artifact"]["bytes"] == 18
    assert FakeYOLO.calls[0]["format"] == "onnx"
    assert FakeYOLO.calls[0]["imgsz"] == 320
    assert not list(output.glob(".onnx-export-*"))


def test_export_overwrites_outputs_when_enabled(
    tmp_path: Path,
    fake_export: None,
) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"selected-weights")
    output = tmp_path / "output"
    output.mkdir()
    (output / "model.onnx").write_bytes(b"old-model")
    (output / "manifest.json").write_text(
        "old-manifest",
        encoding="utf-8",
    )
    config = write_config(
        tmp_path / "config.yaml",
        weights,
        output,
        output__overwrite=True,
    )

    result = onnx_export.export_onnx(config)

    assert result.onnx_path.read_bytes() == b"fake-onnx-artifact"
    payload = json.loads(result.manifest_path.read_text())
    assert payload["artifact"]["bytes"] == 18


def test_main_returns_two_for_export_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        onnx_export,
        "run_export_command",
        lambda path: (_ for _ in ()).throw(ValueError("invalid")),
    )

    assert onnx_export.main(["--config", "invalid.yaml"]) == 2
    assert "ONNX export error: invalid" in capsys.readouterr().err


def test_main_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        onnx_export,
        "run_export_command",
        lambda path: 0,
    )

    assert onnx_export.main(["--config", "config.yaml"]) == 0

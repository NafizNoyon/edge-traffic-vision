from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from edge_traffic_vision.training_cli import (
    DEFAULT_CONFIG_PATH,
    main,
    parse_arguments,
    run_training_command,
)
from edge_traffic_vision.training_readiness import (
    build_readiness_report,
    write_readiness_reports,
)


def _write_training_fixture(
    tmp_path: Path,
) -> tuple[Path, Path]:
    dataset_root = tmp_path / "dataset"
    output_directory = tmp_path / "reports"

    for relative_directory in (
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
    ):
        (dataset_root / relative_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

    (dataset_root / "images/train/frame_train.jpg").write_bytes(
        b"training-image"
    )
    (dataset_root / "images/val/frame_val.jpg").write_bytes(
        b"validation-image"
    )

    (dataset_root / "labels/train/frame_train.txt").write_text(
        (
            "0 0.5 0.5 0.2 0.3\n"
            "0 0.4 0.4 0.1 0.1\n"
        ),
        encoding="utf-8",
    )
    (dataset_root / "labels/val/frame_val.txt").write_text(
        "1 0.5 0.5 0.2 0.3\n",
        encoding="utf-8",
    )

    dataset_config = {
        "path": dataset_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "car",
            1: "bus",
        },
    }

    dataset_config_path = tmp_path / "dataset.yaml"
    dataset_config_path.write_text(
        yaml.safe_dump(
            dataset_config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    training_config = {
        "version": 1,
        "model": {
            "weights": "yolo11n.pt",
            "task": "detect",
        },
        "dataset": {
            "yaml": dataset_config_path.as_posix(),
        },
        "training": {
            "epochs": 1,
            "image_size": 320,
            "batch_size": 4,
            "device": "cpu",
            "workers": 0,
            "fraction": 1.0,
            "seed": 42,
            "deterministic": True,
            "amp": False,
            "cache": False,
            "validate": False,
            "plots": False,
        },
        "output": {
            "project_directory": output_directory.as_posix(),
            "run_name": "test_run",
            "exist_ok": False,
        },
    }

    training_config_path = tmp_path / "training.yaml"
    training_config_path.write_text(
        yaml.safe_dump(
            training_config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    return training_config_path, output_directory


def test_parse_arguments_uses_default_config() -> None:
    arguments = parse_arguments([])

    assert arguments.config == DEFAULT_CONFIG_PATH
    assert arguments.preflight_only is False


def test_parse_arguments_accepts_preflight_flag(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "training.yaml"

    arguments = parse_arguments(
        [
            "--config",
            str(config_path),
            "--preflight-only",
        ]
    )

    assert arguments.config == config_path
    assert arguments.preflight_only is True


def test_build_readiness_report_summarizes_dataset(
    tmp_path: Path,
) -> None:
    config_path, output_directory = _write_training_fixture(
        tmp_path
    )

    payload, resolved_output = build_readiness_report(
        config_path
    )

    assert payload["schema_version"] == 1
    assert payload["status"] == "ready"
    assert payload["summary"] == {
        "image_count": 2,
        "label_count": 2,
        "annotation_count": 3,
        "class_count": 2,
        "imbalance_ratio": 2.0,
    }
    assert payload["splits"]["train"]["annotation_count"] == 2
    assert payload["splits"]["val"]["annotation_count"] == 1
    assert resolved_output == output_directory.resolve()

    warning_codes = [
        warning["code"]
        for warning in payload["warnings"]
    ]

    assert warning_codes == [
        "rare_class",
        "rare_class",
    ]


def test_write_readiness_reports_creates_json_and_csv(
    tmp_path: Path,
) -> None:
    config_path, output_directory = _write_training_fixture(
        tmp_path
    )
    payload, _ = build_readiness_report(config_path)

    report_paths = write_readiness_reports(
        payload,
        output_directory,
    )

    assert report_paths.json_path.is_file()
    assert report_paths.csv_path.is_file()

    json_payload = json.loads(
        report_paths.json_path.read_text(encoding="utf-8")
    )
    csv_lines = report_paths.csv_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert json_payload["summary"]["annotation_count"] == 3
    assert csv_lines[0] == (
        "split,class_id,class_name,annotation_count"
    )
    assert len(csv_lines) == 7


def test_preflight_command_writes_reports_without_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, output_directory = _write_training_fixture(
        tmp_path
    )

    exit_code = run_training_command(
        config_path,
        preflight_only=True,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Status: READY" in captured.out
    assert "Annotations: 3" in captured.out
    assert "--preflight-only was used" in captured.out
    assert (
        output_directory / "readiness_report.json"
    ).is_file()


def test_training_command_delegates_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, output_directory = _write_training_fixture(
        tmp_path
    )
    expected_run_directory = output_directory / "test_run"
    received_paths: list[Path] = []

    def fake_training(value: str | Path) -> Path:
        received_paths.append(Path(value))
        return expected_run_directory

    monkeypatch.setattr(
        "edge_traffic_vision.training_cli.run_ultralytics_training",
        fake_training,
    )

    exit_code = run_training_command(
        config_path,
        preflight_only=False,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert received_paths == [config_path]
    assert "Training completed." in captured.out
    assert str(expected_run_directory) in captured.out


def test_main_returns_two_for_missing_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--config",
            str(tmp_path / "missing.yaml"),
            "--preflight-only",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Training error:" in captured.err
    assert "Configuration file not found" in captured.err

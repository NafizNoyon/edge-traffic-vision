from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edge_traffic_vision.data.cli import (
    DEFAULT_CONFIG_PATH,
    main,
    parse_arguments,
    run_dataset_check,
)


def _write_config(
    tmp_path: Path,
    *,
    fail_on_error: bool = True,
) -> tuple[Path, Path, Path, Path]:
    images_directory = tmp_path / "images"
    labels_directory = tmp_path / "labels"
    output_directory = tmp_path / "reports"

    images_directory.mkdir(parents=True)
    labels_directory.mkdir(parents=True)

    raw_config = {
        "version": 1,
        "dataset": {
            "format": "yolo",
            "images_directory": images_directory.as_posix(),
            "labels_directory": labels_directory.as_posix(),
            "matching_strategy": "filename_stem",
            "class_count": 2,
        },
        "validation": {
            "require_label_for_each_image": True,
            "require_image_for_each_label": True,
            "allow_empty_label_files": True,
            "verify_image_readability": True,
            "check_normalized_coordinates": True,
            "check_positive_box_dimensions": True,
            "check_duplicate_annotations": True,
            "minimum_image_width": 32,
            "minimum_image_height": 32,
            "allowed_image_extensions": [
                ".jpg",
                ".png",
            ],
        },
        "reporting": {
            "output_directory": output_directory.as_posix(),
            "json_filename": "validation_report.json",
            "csv_filename": "validation_issues.csv",
            "fail_on_error": fail_on_error,
        },
    }

    config_path = tmp_path / "dataset_validation.yaml"
    config_path.write_text(
        yaml.safe_dump(
            raw_config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    return (
        config_path,
        images_directory,
        labels_directory,
        output_directory,
    )


def _write_image(path: Path) -> None:
    image = np.zeros(
        (64, 96, 3),
        dtype=np.uint8,
    )

    success, encoded_image = cv2.imencode(
        path.suffix,
        image,
    )

    assert success is True
    path.write_bytes(encoded_image.tobytes())


def test_parse_arguments_uses_default_config() -> None:
    arguments = parse_arguments([])

    assert arguments.config == DEFAULT_CONFIG_PATH


def test_parse_arguments_accepts_custom_config(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "custom.yaml"

    arguments = parse_arguments(
        [
            "--config",
            str(config_path),
        ]
    )

    assert arguments.config == config_path


def test_run_dataset_check_returns_zero_for_valid_dataset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (
        config_path,
        images_directory,
        labels_directory,
        output_directory,
    ) = _write_config(tmp_path)

    _write_image(
        images_directory / "frame.png"
    )

    (
        labels_directory / "frame.txt"
    ).write_text(
        "0 0.5 0.5 0.2 0.3\n",
        encoding="utf-8",
    )

    exit_code = run_dataset_check(config_path)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Status: VALID" in captured.out
    assert "Matched pairs: 1" in captured.out
    assert "Annotations: 1" in captured.out
    assert (
        output_directory / "validation_report.json"
    ).is_file()
    assert (
        output_directory / "validation_issues.csv"
    ).is_file()


def test_run_dataset_check_returns_one_for_invalid_dataset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (
        config_path,
        _,
        _,
        output_directory,
    ) = _write_config(tmp_path)

    exit_code = run_dataset_check(config_path)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Status: INVALID" in captured.out
    assert "empty_dataset: 1" in captured.out
    assert (
        output_directory / "validation_report.json"
    ).is_file()
    assert (
        output_directory / "validation_issues.csv"
    ).is_file()


def test_run_dataset_check_respects_fail_on_error_false(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _, _, _ = _write_config(
        tmp_path,
        fail_on_error=False,
    )

    exit_code = run_dataset_check(config_path)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Status: INVALID" in captured.out
    assert "Errors: 1" in captured.out


def test_main_returns_two_for_missing_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--config",
            str(tmp_path / "missing.yaml"),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Dataset validation error:" in captured.err
    assert "configuration not found" in captured.err


def test_main_returns_two_for_invalid_yaml(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        "dataset: [",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--config",
            str(config_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Dataset validation error:" in captured.err
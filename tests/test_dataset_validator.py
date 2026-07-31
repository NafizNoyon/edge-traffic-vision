from pathlib import Path
from typing import Any

import pytest
import yaml

from edge_traffic_vision.data.validator import PROJECT_ROOT, load_config


def _valid_config() -> dict[str, Any]:
    return {
        "version": 1,
        "dataset": {
            "format": "yolo",
            "images_directory": "data/raw/images",
            "labels_directory": "data/raw/annotations",
            "matching_strategy": "filename_stem",
            "class_count": 4,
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
            "allowed_image_extensions": [".jpg", ".png"],
        },
        "reporting": {
            "output_directory": "reports/dataset_validation",
            "json_filename": "validation_report.json",
            "csv_filename": "validation_issues.csv",
            "fail_on_error": True,
        },
    }


def _write_config(
    tmp_path: Path,
    config: object,
) -> Path:
    config_path = tmp_path / "dataset_validation.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def test_load_config_returns_typed_settings(tmp_path: Path) -> None:
    config = load_config(
        _write_config(tmp_path, _valid_config())
    )

    assert config.version == 1
    assert config.dataset.annotation_format == "yolo"
    assert config.dataset.matching_strategy == "filename_stem"
    assert config.dataset.class_count == 4
    assert config.dataset.images_directory == (
        PROJECT_ROOT / "data/raw/images"
    )
    assert config.validation.allowed_image_extensions == (
        ".jpg",
        ".png",
    )
    assert config.reporting.fail_on_error is True


def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(
        FileNotFoundError,
        match="configuration not found",
    ):
        load_config(missing_path)


def test_load_config_rejects_non_mapping_root(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        ["invalid", "root"],
    )

    with pytest.raises(
        TypeError,
        match="'root' must be a YAML mapping",
    ):
        load_config(config_path)


def test_load_config_rejects_unsupported_format(
    tmp_path: Path,
) -> None:
    raw_config = _valid_config()
    raw_config["dataset"]["format"] = "coco"

    with pytest.raises(
        ValueError,
        match="Only the 'yolo' annotation format",
    ):
        load_config(
            _write_config(tmp_path, raw_config)
        )


def test_load_config_rejects_invalid_boolean(
    tmp_path: Path,
) -> None:
    raw_config = _valid_config()
    raw_config["validation"][
        "verify_image_readability"
    ] = "true"

    with pytest.raises(
        TypeError,
        match="verify_image_readability",
    ):
        load_config(
            _write_config(tmp_path, raw_config)
        )


def test_load_config_rejects_extension_without_dot(
    tmp_path: Path,
) -> None:
    raw_config = _valid_config()
    raw_config["validation"][
        "allowed_image_extensions"
    ] = ["jpg"]

    with pytest.raises(
        ValueError,
        match="must start with",
    ):
        load_config(
            _write_config(tmp_path, raw_config)
        )
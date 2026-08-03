from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from edge_traffic_vision.data.ingestion_config import load_config


def _base_config(tmp_path: Path) -> dict[str, Any]:
    """Create a valid ingestion configuration for testing."""
    return {
        "version": 1,
        "source": {
            "dataset": "bdd100k",
            "task": "object_detection",
            "format": "bdd100k_json",
            "train_images_directory": (
                tmp_path / "raw" / "images" / "train"
            ).as_posix(),
            "validation_images_directory": (
                tmp_path / "raw" / "images" / "val"
            ).as_posix(),
            "train_annotations_file": (
                tmp_path / "raw" / "labels" / "det_train.json"
            ).as_posix(),
            "validation_annotations_file": (
                tmp_path / "raw" / "labels" / "det_val.json"
            ).as_posix(),
        },
        "selection": {
            "mode": "pilot",
            "strategy": "class_coverage_then_seeded_random",
            "random_seed": 42,
            "train_image_limit": 2000,
            "validation_image_limit": 500,
            "preserve_source_splits": True,
            "require_all_classes": True,
        },
        "schema": {
            "path": (
                tmp_path / "configs" / "class_schema.yaml"
            ).as_posix(),
            "class_count": 10,
            "unknown_category": "error",
        },
        "output": {
            "images_root": (
                tmp_path / "interim" / "images"
            ).as_posix(),
            "labels_root": (
                tmp_path / "interim" / "labels"
            ).as_posix(),
            "manifest_path": (
                tmp_path / "metadata" / "manifest.csv"
            ).as_posix(),
        },
        "policy": {
            "image_transfer_mode": "copy",
            "overwrite_existing": False,
            "verify_source_files": True,
            "deterministic_selection": True,
        },
    }


def _write_config(
    tmp_path: Path,
    config: dict[str, Any],
) -> Path:
    """Write a YAML configuration file."""
    config_path = tmp_path / "dataset_ingestion.yaml"
    config_path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return config_path


def test_load_config_returns_expected_values(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        _base_config(tmp_path),
    )

    config = load_config(config_path)

    assert config.version == 1
    assert config.source.dataset == "bdd100k"
    assert config.source.source_format == "bdd100k_json"
    assert config.selection.random_seed == 42
    assert config.selection.train_image_limit == 2000
    assert config.selection.validation_image_limit == 500
    assert config.schema.class_count == 10
    assert config.policy.image_transfer_mode == "copy"


def test_missing_config_raises_file_not_found(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(
        FileNotFoundError,
        match="Dataset ingestion configuration not found",
    ):
        load_config(missing_path)


def test_unsupported_version_is_rejected(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["version"] = 2
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="Unsupported dataset ingestion configuration version",
    ):
        load_config(config_path)


def test_unsupported_source_format_is_rejected(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["source"]["format"] = "yolo"
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="source.format",
    ):
        load_config(config_path)


@pytest.mark.parametrize(
    "invalid_seed",
    [-1, True],
)
def test_invalid_random_seed_is_rejected(
    tmp_path: Path,
    invalid_seed: int | bool,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["selection"]["random_seed"] = invalid_seed
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="selection.random_seed",
    ):
        load_config(config_path)


def test_identical_source_image_directories_are_rejected(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["source"]["validation_images_directory"] = (
        raw_config["source"]["train_images_directory"]
    )
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="image directories must be different",
    ):
        load_config(config_path)


def test_non_json_annotation_file_is_rejected(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["source"]["train_annotations_file"] = (
        tmp_path / "det_train.txt"
    ).as_posix()
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="train_annotations_file",
    ):
        load_config(config_path)


def test_non_csv_manifest_is_rejected(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["output"]["manifest_path"] = (
        tmp_path / "manifest.json"
    ).as_posix()
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="output.manifest_path",
    ):
        load_config(config_path)


def test_balanced_selection_settings_are_loaded(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["selection"]["strategy"] = (
        "annotation_balanced_then_seeded_random"
    )
    raw_config["selection"]["minimum_annotations_per_class"] = 50
    raw_config["selection"]["require_minimum_annotations"] = False
    config_path = _write_config(tmp_path, raw_config)

    config = load_config(config_path)

    assert config.selection.strategy == (
        "annotation_balanced_then_seeded_random"
    )
    assert (
        config.selection.minimum_annotations_per_class
        == 50
    )
    assert config.selection.require_minimum_annotations is False


def test_balanced_strategy_requires_annotation_target(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["selection"]["strategy"] = (
        "annotation_balanced_then_seeded_random"
    )
    raw_config["selection"]["require_minimum_annotations"] = False
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="selection.minimum_annotations_per_class",
    ):
        load_config(config_path)


def test_balanced_target_policy_must_be_boolean(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["selection"]["strategy"] = (
        "annotation_balanced_then_seeded_random"
    )
    raw_config["selection"]["minimum_annotations_per_class"] = 50
    raw_config["selection"]["require_minimum_annotations"] = "no"
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        TypeError,
        match="selection.require_minimum_annotations",
    ):
        load_config(config_path)


def test_legacy_strategy_rejects_balanced_target(
    tmp_path: Path,
) -> None:
    raw_config = _base_config(tmp_path)
    raw_config["selection"]["minimum_annotations_per_class"] = 50
    config_path = _write_config(tmp_path, raw_config)

    with pytest.raises(
        ValueError,
        match="only supported",
    ):
        load_config(config_path)

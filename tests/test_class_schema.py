from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from edge_traffic_vision.data.class_schema import load_class_schema


def _base_schema() -> dict[str, Any]:
    """Create a valid canonical class schema for testing."""
    return {
        "version": 1,
        "dataset": "bdd100k",
        "class_count": 10,
        "classes": {
            0: "person",
            1: "rider",
            2: "car",
            3: "truck",
            4: "bus",
            5: "train",
            6: "motorcycle",
            7: "bicycle",
            8: "traffic_light",
            9: "traffic_sign",
        },
        "source_mapping": {
            "pedestrian": 0,
            "rider": 1,
            "car": 2,
            "truck": 3,
            "bus": 4,
            "train": 5,
            "motorcycle": 6,
            "bicycle": 7,
            "traffic light": 8,
            "traffic sign": 9,
        },
        "policy": {
            "preserve_native_categories": True,
            "unknown_category": "error",
            "ignored_source_categories": [
                "other person",
                "other vehicle",
                "trailer",
            ],
        },
    }


def _write_schema(
    tmp_path: Path,
    schema: dict[str, Any],
) -> Path:
    """Write a class-schema YAML file."""
    schema_path = tmp_path / "class_schema.yaml"
    schema_path.write_text(
        yaml.safe_dump(
            schema,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return schema_path


def test_load_class_schema_returns_expected_values(
    tmp_path: Path,
) -> None:
    schema_path = _write_schema(
        tmp_path,
        _base_schema(),
    )

    schema = load_class_schema(schema_path)

    assert schema.version == 1
    assert schema.dataset == "bdd100k"
    assert schema.class_count == 10
    assert schema.class_names == (
        "person",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
        "traffic_light",
        "traffic_sign",
    )
    assert schema.source_mapping["motorcycle"] == 6
    assert schema.source_mapping["bicycle"] == 7
    assert schema.policy.preserve_native_categories is True
    assert schema.policy.unknown_category == "error"
    assert schema.policy.ignored_source_categories == (
        "other person",
        "other vehicle",
        "trailer",
    )


def test_missing_schema_raises_file_not_found(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(
        FileNotFoundError,
        match="Class schema not found",
    ):
        load_class_schema(missing_path)


def test_unsupported_version_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["version"] = 2
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="Unsupported class schema version",
    ):
        load_class_schema(schema_path)


def test_unsupported_dataset_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["dataset"] = "coco"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="'dataset' must be one of",
    ):
        load_class_schema(schema_path)


def test_non_contiguous_class_ids_are_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["classes"].pop(9)
    raw_schema["classes"][10] = "traffic_sign"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="Class identifiers must be contiguous",
    ):
        load_class_schema(schema_path)


def test_duplicate_canonical_names_are_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["classes"][1] = "person"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="Canonical class names must be unique",
    ):
        load_class_schema(schema_path)


def test_invalid_canonical_name_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["classes"][8] = "traffic light"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="lowercase snake_case",
    ):
        load_class_schema(schema_path)


def test_invalid_source_mapping_target_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["source_mapping"]["motorcycle"] = 10
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="maps to invalid class identifier",
    ):
        load_class_schema(schema_path)


def test_incomplete_source_mapping_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["source_mapping"].pop("traffic sign")
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="must cover every canonical class identifier",
    ):
        load_class_schema(schema_path)


def test_uppercase_source_category_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["source_mapping"]["Pedestrian"] = (
        raw_schema["source_mapping"].pop("pedestrian")
    )
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="Source category names must use lowercase text",
    ):
        load_class_schema(schema_path)


def test_non_boolean_preserve_policy_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["preserve_native_categories"] = "true"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        TypeError,
        match="policy.preserve_native_categories",
    ):
        load_class_schema(schema_path)


def test_unsupported_unknown_category_policy_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["unknown_category"] = "ignore"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="policy.unknown_category",
    ):
        load_class_schema(schema_path)

def test_ignored_source_categories_must_be_a_list(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["ignored_source_categories"] = "trailer"
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        TypeError,
        match="policy.ignored_source_categories",
    ):
        load_class_schema(schema_path)


def test_duplicate_ignored_source_category_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["ignored_source_categories"] = [
        "trailer",
        "trailer",
    ]
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="duplicate entries",
    ):
        load_class_schema(schema_path)


def test_uppercase_ignored_source_category_is_rejected(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["ignored_source_categories"] = [
        "Trailer",
    ]
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="lowercase text",
    ):
        load_class_schema(schema_path)


def test_ignored_source_category_cannot_also_be_mapped(
    tmp_path: Path,
) -> None:
    raw_schema = _base_schema()
    raw_schema["policy"]["ignored_source_categories"] = [
        "car",
    ]
    schema_path = _write_schema(tmp_path, raw_schema)

    with pytest.raises(
        ValueError,
        match="must not also appear",
    ):
        load_class_schema(schema_path)

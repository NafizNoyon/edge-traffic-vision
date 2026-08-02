from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from edge_traffic_vision.data.bdd100k import (
    load_detection_annotations,
)


def _valid_label() -> dict[str, Any]:
    """Create one valid BDD100K detection label."""
    return {
        "id": "label-1",
        "category": "car",
        "attributes": {
            "occluded": False,
            "truncated": False,
        },
        "box2d": {
            "x1": 100.0,
            "y1": 50.0,
            "x2": 300.0,
            "y2": 200.0,
        },
    }


def _valid_frame(
    name: str = "sample.jpg",
) -> dict[str, Any]:
    """Create one valid BDD100K detection frame."""
    return {
        "name": name,
        "attributes": {
            "weather": "clear",
            "scene": "city street",
            "timeofday": "daytime",
        },
        "labels": [_valid_label()],
    }


def _write_json(
    tmp_path: Path,
    payload: Any,
    filename: str = "annotations.json",
) -> Path:
    """Write a JSON payload for parser testing."""
    annotation_path = tmp_path / filename
    annotation_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return annotation_path


def test_load_detection_annotations_returns_expected_values(
    tmp_path: Path,
) -> None:
    annotation_path = _write_json(
        tmp_path,
        [_valid_frame()],
    )

    dataset = load_detection_annotations(annotation_path)

    assert dataset.source_path == annotation_path
    assert dataset.frame_count == 1
    assert dataset.annotation_count == 1

    frame = dataset.frames[0]
    label = frame.labels[0]

    assert frame.name == "sample.jpg"
    assert frame.attributes["weather"] == "clear"
    assert label.label_id == "label-1"
    assert label.category == "car"
    assert label.box.x1 == 100.0
    assert label.box.y1 == 50.0
    assert label.box.x2 == 300.0
    assert label.box.y2 == 200.0
    assert label.box.width == 200.0
    assert label.box.height == 150.0
    assert label.attributes["occluded"] is False


def test_missing_annotation_file_raises_file_not_found(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.json"

    with pytest.raises(
        FileNotFoundError,
        match="BDD100K detection annotation file not found",
    ):
        load_detection_annotations(missing_path)


def test_annotation_root_must_be_array(
    tmp_path: Path,
) -> None:
    annotation_path = _write_json(
        tmp_path,
        {"name": "sample.jpg"},
    )

    with pytest.raises(
        TypeError,
        match="root must be a JSON array",
    ):
        load_detection_annotations(annotation_path)


def test_empty_annotation_array_is_rejected(
    tmp_path: Path,
) -> None:
    annotation_path = _write_json(
        tmp_path,
        [],
    )

    with pytest.raises(
        ValueError,
        match="must contain frames",
    ):
        load_detection_annotations(annotation_path)


def test_duplicate_frame_names_are_case_insensitive(
    tmp_path: Path,
) -> None:
    annotation_path = _write_json(
        tmp_path,
        [
            _valid_frame("sample.jpg"),
            _valid_frame("SAMPLE.JPG"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate BDD100K frame name",
    ):
        load_detection_annotations(annotation_path)


@pytest.mark.parametrize(
    "invalid_name",
    [
        "nested/image.jpg",
        r"nested\image.jpg",
        ".",
        "..",
    ],
)
def test_frame_name_must_be_plain_filename(
    tmp_path: Path,
    invalid_name: str,
) -> None:
    annotation_path = _write_json(
        tmp_path,
        [_valid_frame(invalid_name)],
    )

    with pytest.raises(
        ValueError,
        match="only an image filename",
    ):
        load_detection_annotations(annotation_path)


def test_labels_must_be_array(
    tmp_path: Path,
) -> None:
    frame = _valid_frame()
    frame["labels"] = {"category": "car"}

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    with pytest.raises(
        TypeError,
        match="labels.*must be a JSON array",
    ):
        load_detection_annotations(annotation_path)


def test_missing_labels_are_treated_as_empty(
    tmp_path: Path,
) -> None:
    frame = _valid_frame()
    frame.pop("labels")

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    dataset = load_detection_annotations(annotation_path)

    assert dataset.frame_count == 1
    assert dataset.annotation_count == 0
    assert dataset.frames[0].labels == ()


@pytest.mark.parametrize(
    ("coordinate", "value", "message"),
    [
        ("x2", 100.0, "x2 greater than x1"),
        ("y2", 50.0, "y2 greater than y1"),
    ],
)
def test_non_positive_box_dimensions_are_rejected(
    tmp_path: Path,
    coordinate: str,
    value: float,
    message: str,
) -> None:
    frame = _valid_frame()
    frame["labels"][0]["box2d"][coordinate] = value

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        load_detection_annotations(annotation_path)


def test_non_finite_box_coordinate_is_rejected(
    tmp_path: Path,
) -> None:
    frame = _valid_frame()
    frame["labels"][0]["box2d"]["x1"] = float("nan")

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    with pytest.raises(
        ValueError,
        match="must be a finite number",
    ):
        load_detection_annotations(annotation_path)


def test_integer_label_id_is_normalized_to_string(
    tmp_path: Path,
) -> None:
    frame = _valid_frame()
    frame["labels"][0]["id"] = 7

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    dataset = load_detection_annotations(annotation_path)

    assert dataset.frames[0].labels[0].label_id == "7"


def test_boolean_label_id_is_rejected(
    tmp_path: Path,
) -> None:
    frame = _valid_frame()
    frame["labels"][0]["id"] = True

    annotation_path = _write_json(
        tmp_path,
        [frame],
    )

    with pytest.raises(
        TypeError,
        match="must be a string, integer, or null",
    ):
        load_detection_annotations(annotation_path)
